// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package tooloutputclipping_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/exp/tooloutputclipping"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
)

// digits is a text of 1,000 characters in which every kept part can be told
// from its neighbors.
var digits = strings.Repeat("0123456789", 100)

// clippedChars and clippedItems are the markers the plugin leaves in a string
// and in a list.
func clippedChars(clipped, original int) string {
	return fmt.Sprintf("... [clipped %d chars; original %d chars] ...", clipped, original)
}

func clippedItems(clipped, original int) string {
	return fmt.Sprintf("... [clipped %d items; original %d items] ...", clipped, original)
}

// rows returns n strings of 8 characters: row_0000, row_0001 and so on.
func rows(n int) []any {
	out := make([]any, n)
	for i := range out {
		out[i] = fmt.Sprintf("row_%04d", i)
	}
	return out
}

func toJSON(t *testing.T, v any) string {
	t.Helper()
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		t.Fatal(err)
	}
	return strings.TrimSuffix(buf.String(), "\n")
}

func chars(t *testing.T, v any) int {
	t.Helper()
	return utf8.RuneCountInString(toJSON(t, v))
}

type namedTool string

func (n namedTool) Name() string      { return string(n) }
func (namedTool) Description() string { return "" }
func (namedTool) IsLongRunning() bool { return false }

func toolContext(t *testing.T, artifacts agent.Artifacts, callID string) agent.Context {
	t.Helper()
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Artifacts: artifacts})
	return agent.NewToolContext(ic, callID, nil, nil)
}

func newPlugin(t *testing.T, cfg tooloutputclipping.Config) *plugin.Plugin {
	t.Helper()
	p, err := tooloutputclipping.New(cfg)
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	return p
}

// afterTool runs the plugin built from cfg on the outcome of a call of
// toolName. It returns the result the plugin puts in its place, or nil if the
// plugin leaves the call alone.
func afterTool(t *testing.T, ctx agent.Context, cfg tooloutputclipping.Config, toolName string, result map[string]any, toolErr error) map[string]any {
	t.Helper()
	got, err := newPlugin(t, cfg).AfterToolCallback()(ctx, namedTool(toolName), nil, result, toolErr)
	if err != nil {
		t.Fatalf("AfterToolCallback() error = %v, want nil", err)
	}
	return got
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	for _, tc := range []struct {
		name string
		cfg  tooloutputclipping.Config
		want string
	}{
		{"negative MaxChars", tooloutputclipping.Config{MaxChars: -1}, "MaxChars"},
		{"unknown strategy", tooloutputclipping.Config{Strategy: "middle"}, "Strategy"},
		{"negative HeadRatio", tooloutputclipping.Config{HeadRatio: -0.1}, "HeadRatio"},
		{"HeadRatio of one", tooloutputclipping.Config{HeadRatio: 1}, "HeadRatio"},
		{"HeadRatio that is not a number", tooloutputclipping.Config{HeadRatio: math.NaN()}, "HeadRatio"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tooloutputclipping.New(tc.cfg); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("New() error = %v, want one that names %s", err, tc.want)
			}
		})
	}
}

func TestName(t *testing.T) {
	for _, tc := range []struct{ name, want string }{
		{"", tooloutputclipping.DefaultName},
		{"custom", "custom"},
	} {
		if got := newPlugin(t, tooloutputclipping.Config{Name: tc.name}).Name(); got != tc.want {
			t.Errorf("New(Name: %q).Name() = %q, want %q", tc.name, got, tc.want)
		}
	}
}

// What the caller does with its slices after New must not change the plugin,
// which may be in use by then, and New must not write to them.
func TestNewCopiesToolNames(t *testing.T) {
	names, excluded := []string{"fetch", "search"}, []string{"read"}
	p := newPlugin(t, tooloutputclipping.Config{MaxChars: 100, ToolNames: names, ExcludedToolNames: excluded})
	names[1], excluded[0] = "read", "search"
	got, err := p.AfterToolCallback()(toolContext(t, nil, "call-1"), namedTool("search"), nil, map[string]any{"log": digits}, nil)
	if got == nil || err != nil {
		t.Errorf("AfterToolCallback() = %v, %v, want search still clipped", got, err)
	}
}

func TestLeavesCallAlone(t *testing.T) {
	long := map[string]any{"log": digits}
	for _, tc := range []struct {
		name   string
		cfg    tooloutputclipping.Config
		tool   string
		result map[string]any
		err    error
	}{
		{
			name:   "result within the default of 20,000 characters",
			result: map[string]any{"log": strings.Repeat("a", 20_000-len(`{"log":""}`))},
		},
		{
			name:   "result within MaxChars characters but not bytes",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"log": strings.Repeat("日", 90)},
		},
		{
			name:   "result that JSON cannot hold",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"log": digits, "done": make(chan int)},
		},
		{
			name:   "tool that is not in ToolNames",
			cfg:    tooloutputclipping.Config{MaxChars: 100, ToolNames: []string{"fetch"}},
			result: long,
		},
		{
			name:   "tool in ExcludedToolNames",
			cfg:    tooloutputclipping.Config{MaxChars: 100, ToolNames: []string{"search"}, ExcludedToolNames: []string{"search"}},
			result: long,
		},
		{
			name: "error of a tool that is not in ToolNames",
			cfg:  tooloutputclipping.Config{MaxChars: 100, ToolNames: []string{"fetch"}},
			err:  errors.New(digits),
		},
		{
			name: "error of a tool in ExcludedToolNames",
			cfg:  tooloutputclipping.Config{MaxChars: 100, ExcludedToolNames: []string{"search"}},
			err:  errors.New(digits),
		},
		{
			name:   "set_model_response, whose result is the agent's answer",
			cfg:    tooloutputclipping.Config{MaxChars: 100, ToolNames: []string{"set_model_response"}},
			tool:   "set_model_response",
			result: long,
		},
		{
			name:   "load_artifacts, which reads its result back",
			cfg:    tooloutputclipping.Config{MaxChars: 100, ToolNames: []string{"load_artifacts"}},
			tool:   "load_artifacts",
			result: map[string]any{"artifact_names": rows(100)},
		},
		{
			name: "short error",
			cfg:  tooloutputclipping.Config{MaxChars: 100},
			err:  errors.New("no such file"),
		},
		{
			// The model is told only that the tool failed, so there is
			// nothing long to clip, and the panic value and stack must not
			// reach the model in clipped form either.
			name: "panic with a long stack",
			cfg:  tooloutputclipping.Config{MaxChars: 100},
			err:  toolinternal.NewPanicError("search", "boom", []byte(digits)),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			toolName := tc.tool
			if toolName == "" {
				toolName = "search"
			}
			tc.cfg.SaveToArtifact = true
			artifacts := artifactsIn(artifact.InMemoryService())
			if got := afterTool(t, toolContext(t, artifacts, "call-1"), tc.cfg, toolName, tc.result, tc.err); got != nil {
				t.Errorf("AfterToolCallback() = %v, want nil", got)
			}
			saved, err := artifacts.List(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if len(saved.FileNames) != 0 {
				t.Errorf("artifacts = %v, want none", saved.FileNames)
			}
		})
	}
}

func TestClipsAboveDefaultMaxChars(t *testing.T) {
	result := map[string]any{"log": strings.Repeat("a", 20_001-len(`{"log":""}`))}
	got := afterTool(t, toolContext(t, nil, "call-1"), tooloutputclipping.Config{}, "search", result, nil)
	if n := chars(t, got); n != 20_000 {
		t.Errorf("result of 20,001 characters became one of %d, want 20,000", n)
	}
}

func TestClip(t *testing.T) {
	type page struct {
		URL  string `json:"url"`
		Text string `json:"text"`
	}
	// wide has too many fields to take less than 724 characters.
	wide := map[string]any{"text": digits}
	for i := range 60 {
		wide[fmt.Sprintf("key_%02d", i)] = float64(i)
	}
	wideJSON := toJSON(t, wide)
	wideCut := maps.Clone(wide)
	wideCut["text"] = "..."
	for _, tc := range []struct {
		name   string
		cfg    tooloutputclipping.Config
		result map[string]any
		want   map[string]any
	}{
		{
			name:   "keeps both ends of a string",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"log": digits},
			want:   map[string]any{"log": digits[:21] + clippedChars(958, 1000) + digits[979:]},
		},
		{
			name:   "keeps the head of a string",
			cfg:    tooloutputclipping.Config{MaxChars: 100, Strategy: tooloutputclipping.StrategyHead},
			result: map[string]any{"log": digits},
			want:   map[string]any{"log": digits[:42] + clippedChars(958, 1000)},
		},
		{
			name:   "keeps the tail of a string",
			cfg:    tooloutputclipping.Config{MaxChars: 100, Strategy: tooloutputclipping.StrategyTail},
			result: map[string]any{"log": digits},
			want:   map[string]any{"log": clippedChars(958, 1000) + digits[958:]},
		},
		{
			name:   "divides a string by HeadRatio",
			cfg:    tooloutputclipping.Config{MaxChars: 100, HeadRatio: 0.8},
			result: map[string]any{"log": digits},
			want:   map[string]any{"log": digits[:33] + clippedChars(958, 1000) + digits[991:]},
		},
		{
			name:   "gives each end at least one character",
			cfg:    tooloutputclipping.Config{MaxChars: 60, HeadRatio: 0.01},
			result: map[string]any{"log": digits},
			want:   map[string]any{"log": digits[:1] + clippedChars(998, 1000) + digits[999:]},
		},
		{
			name:   "counts characters, not bytes",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"日": strings.Repeat("日", 1000)},
			want:   map[string]any{"日": strings.Repeat("日", 22) + clippedChars(956, 1000) + strings.Repeat("日", 22)},
		},
		{
			name:   "counts a character that JSON escapes as its escape",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{`"`: strings.Repeat(`"`, 1000)},
			want:   map[string]any{`"`: strings.Repeat(`"`, 10) + clippedChars(979, 1000) + strings.Repeat(`"`, 11)},
		},
		{
			name:   "counts a character that only HTML escapes as one",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"log": strings.Repeat("<", 1000)},
			want:   map[string]any{"log": strings.Repeat("<", 21) + clippedChars(958, 1000) + strings.Repeat("<", 21)},
		},
		{
			name:   "marks a string that has only room for the marker",
			cfg:    tooloutputclipping.Config{MaxChars: 57},
			result: map[string]any{"log": digits[:500]},
			want:   map[string]any{"log": clippedChars(500, 500)},
		},
		{
			name:   "marks a string that has no room for the full marker",
			cfg:    tooloutputclipping.Config{MaxChars: 58},
			result: map[string]any{"log": digits},
			want:   map[string]any{"log": digits[:22] + "..." + digits[977:]},
		},
		{
			name:   "cuts a string that is one longer than the short marker",
			cfg:    tooloutputclipping.Config{MaxChars: 11},
			result: map[string]any{"a": "abcd"},
			want:   map[string]any{"a": "..."},
		},
		{
			name:   "keeps short fields next to a long one",
			cfg:    tooloutputclipping.Config{MaxChars: 120},
			result: map[string]any{"status": "ok", "count": 3, "log": digits},
			want:   map[string]any{"status": "ok", "count": 3.0, "log": digits[:19] + clippedChars(962, 1000) + digits[981:]},
		},
		{
			name:   "divides the room between long fields, in the order of their names",
			cfg:    tooloutputclipping.Config{MaxChars: 120},
			result: map[string]any{"a": digits, "b": digits},
			want: map[string]any{
				"a": digits[:2] + clippedChars(996, 1000) + digits[998:],
				"b": digits[:2] + clippedChars(995, 1000) + digits[997:],
			},
		},
		{
			// The names in a take more than its half of MaxChars, so its long
			// values shrink to a marker and b gets what is left.
			name: "gives no room to the values of a map that is too long without them",
			cfg:  tooloutputclipping.Config{MaxChars: 200},
			result: map[string]any{
				"a": map[string]any{
					strings.Repeat("n", 110): 1, "x": map[string]any{}, "y": []any{}, "z": map[string]any{"p": digits, "q": digits},
				},
				"b": digits + digits + digits,
			},
			want: map[string]any{
				"a": map[string]any{
					strings.Repeat("n", 110): 1.0, "x": map[string]any{}, "y": []any{}, "z": map[string]any{"p": "...", "q": "..."},
				},
				"b": digits[:14] + "..." + digits[986:],
			},
		},
		{
			name:   "leaves a nested value whole that just fits",
			cfg:    tooloutputclipping.Config{MaxChars: 137},
			result: map[string]any{"log": digits, "m": map[string]any{`"`: digits[:39], "b": []any{"x", "y"}}},
			want: map[string]any{
				"log": digits[:6] + clippedChars(988, 1000) + digits[994:],
				"m":   map[string]any{`"`: digits[:39], "b": []any{"x", "y"}},
			},
		},
		{
			// b takes 12 characters and a takes 13. If b counted as longer, a
			// would be cut to its third of the 38 that all three share.
			name:   "gives a nested value its place by size",
			cfg:    tooloutputclipping.Config{MaxChars: 56},
			result: map[string]any{"a": digits[:11], "b": map[string]any{"x": "1234"}, "log": digits},
			want:   map[string]any{"a": digits[:11], "b": map[string]any{"x": "1234"}, "log": digits[:4] + "..." + digits[996:]},
		},
		{
			// a, m and rows are cut to a few characters less than their shares,
			// because an escape or an item does not fit in part.
			name: "gives the room that a cut value does not use to the next one",
			cfg:  tooloutputclipping.Config{MaxChars: 500},
			result: map[string]any{
				"a": strings.Repeat("\x01", 50), "m": map[string]any{"k": strings.Repeat("\x01", 60)}, "rows": rows(60), "log": digits,
			},
			want: map[string]any{
				"a":    strings.Repeat("\x01", 5) + clippedChars(39, 50) + strings.Repeat("\x01", 6),
				"m":    map[string]any{"k": strings.Repeat("\x01", 5) + clippedChars(49, 60) + strings.Repeat("\x01", 6)},
				"rows": []any{"row_0000", "row_0001", "row_0002", clippedItems(54, 60), "row_0057", "row_0058", "row_0059"},
				"log":  digits[:38] + clippedChars(923, 1000) + digits[961:],
			},
		},
		{
			name:   "keeps the field next to a long error",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"error": digits, "code": 5},
			want:   map[string]any{"error": digits[:15] + clippedChars(969, 1000) + digits[984:], "code": 5.0},
		},
		{
			name:   "clips a Go error whose JSON is long",
			cfg:    tooloutputclipping.Config{MaxChars: 200},
			result: map[string]any{"error": &fs.PathError{Op: "open", Path: digits, Err: fs.ErrNotExist}, "code": 5},
			want: map[string]any{
				"error": map[string]any{"Op": "open", "Path": digits[:50] + clippedChars(899, 1000) + digits[949:], "Err": map[string]any{}},
				"code":  5.0,
			},
		},
		{
			name:   "keeps both ends of a list",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"rows": rows(1000)},
			want:   map[string]any{"rows": []any{"row_0000", clippedItems(997, 1000), "row_0998", "row_0999"}},
		},
		{
			name:   "divides a list by HeadRatio",
			cfg:    tooloutputclipping.Config{MaxChars: 127, HeadRatio: 0.3},
			result: map[string]any{"rows": rows(1000)},
			want:   map[string]any{"rows": []any{"row_0000", "row_0001", clippedItems(994, 1000), "row_0996", "row_0997", "row_0998", "row_0999"}},
		},
		{
			name:   "keeps the head of a list, with no character left",
			cfg:    tooloutputclipping.Config{MaxChars: 94, Strategy: tooloutputclipping.StrategyHead},
			result: map[string]any{"rows": rows(1000)},
			want:   map[string]any{"rows": []any{"row_0000", "row_0001", "row_0002", clippedItems(997, 1000)}},
		},
		{
			name:   "keeps the tail of a list, one character short of another item",
			cfg:    tooloutputclipping.Config{MaxChars: 104, Strategy: tooloutputclipping.StrategyTail},
			result: map[string]any{"rows": rows(1000)},
			want:   map[string]any{"rows": []any{clippedItems(997, 1000), "row_0997", "row_0998", "row_0999"}},
		},
		{
			name:   "keeps more items at the head of a list when the next at the tail does not fit",
			cfg:    tooloutputclipping.Config{MaxChars: 110, HeadRatio: 0.1},
			result: map[string]any{"rows": append(rows(100), rows(5), "row_0000")},
			want:   map[string]any{"rows": []any{"row_0000", "row_0001", "row_0002", clippedItems(98, 102), "row_0000"}},
		},
		{
			name:   "keeps more items at the tail of a list when the next at the head does not fit",
			cfg:    tooloutputclipping.Config{MaxChars: 110, HeadRatio: 0.9},
			result: map[string]any{"rows": append([]any{"row_0000", rows(5)}, rows(100)...)},
			want:   map[string]any{"rows": []any{"row_0000", clippedItems(98, 102), "row_0097", "row_0098", "row_0099"}},
		},
		{
			name:   "clips the long items at both ends of a list",
			cfg:    tooloutputclipping.Config{MaxChars: 212},
			result: map[string]any{"pages": slices.Repeat([]any{digits}, 200)},
			want: map[string]any{"pages": []any{
				digits[:12] + clippedChars(976, 1000) + digits[988:],
				clippedItems(198, 200),
				digits[:12] + clippedChars(976, 1000) + digits[988:],
			}},
		},
		{
			name:   "clips the long items at the head of a list",
			cfg:    tooloutputclipping.Config{MaxChars: 212, Strategy: tooloutputclipping.StrategyHead},
			result: map[string]any{"pages": slices.Repeat([]any{digits}, 200)},
			want: map[string]any{"pages": []any{
				digits[:24] + clippedChars(976, 1000), digits[:24] + clippedChars(976, 1000), clippedItems(198, 200),
			}},
		},
		{
			name:   "clips the long items at the tail of a list",
			cfg:    tooloutputclipping.Config{MaxChars: 212, Strategy: tooloutputclipping.StrategyTail},
			result: map[string]any{"pages": slices.Repeat([]any{digits}, 200)},
			want: map[string]any{"pages": []any{
				clippedItems(198, 200), clippedChars(976, 1000) + digits[976:], clippedChars(976, 1000) + digits[976:],
			}},
		},
		{
			name:   "leaves out no item when all of them fit once clipped",
			cfg:    tooloutputclipping.Config{MaxChars: 207},
			result: map[string]any{"pages": []any{digits, digits[:70]}},
			want:   map[string]any{"pages": []any{digits[:12] + clippedChars(976, 1000) + digits[988:], digits[:70]}},
		},
		{
			name:   "keeps the last item left, which had no room next to a marker",
			cfg:    tooloutputclipping.Config{MaxChars: 209, HeadRatio: 0.9},
			result: map[string]any{"rows": []any{"row_0000", digits, digits[:70], "row_0003", "row_0004"}},
			want: map[string]any{"rows": []any{
				"row_0000", digits[:22] + clippedChars(975, 1000) + digits[997:], digits[:70], "row_0003", "row_0004",
			}},
		},
		{
			name:   "leaves an item alone that is as short as its marker",
			cfg:    tooloutputclipping.Config{MaxChars: 66},
			result: map[string]any{"rows": append([]any{"abc"}, rows(100)...)},
			want:   map[string]any{"rows": []any{"abc", clippedItems(100, 101)}},
		},
		{
			name:   "gives the only item of a list all of its room",
			cfg:    tooloutputclipping.Config{MaxChars: 110},
			result: map[string]any{"content": []any{map[string]any{"text": digits}}},
			want:   map[string]any{"content": []any{map[string]any{"text": digits[:18] + clippedChars(963, 1000) + digits[981:]}}},
		},
		{
			name:   "keeps the only item of a list as text when it does not fit with its values cut",
			cfg:    tooloutputclipping.Config{MaxChars: 400, HeadRatio: 0.9},
			result: map[string]any{"rows": []any{wide}, "log": digits + digits},
			want: map[string]any{
				"rows": []any{wideJSON[:107] + clippedChars(1602, 1721) + wideJSON[1709:]},
				"log":  digits[:126] + clippedChars(1859, 2000) + digits[985:],
			},
		},
		{
			name:   "keeps the items at both ends of a list when they just fit with their values cut",
			cfg:    tooloutputclipping.Config{MaxChars: 1506},
			result: map[string]any{"rows": []any{wide, wide, wide}},
			want:   map[string]any{"rows": []any{wideCut, clippedItems(1, 3), wideCut}},
		},
		{
			name:   "keeps two items as text rather than one with its values cut",
			cfg:    tooloutputclipping.Config{MaxChars: 1505},
			result: map[string]any{"rows": []any{wide, wide, wide}},
			want: map[string]any{"rows": []any{
				wideJSON[:309] + clippedChars(1103, 1721) + wideJSON[1412:],
				clippedItems(1, 3),
				wideJSON[:309] + clippedChars(1103, 1721) + wideJSON[1412:],
			}},
		},
		{
			name:   "keeps items as text of 100 characters",
			cfg:    tooloutputclipping.Config{MaxChars: 258},
			result: map[string]any{"rows": []any{wide, wide, wide}},
			want: map[string]any{"rows": []any{
				wideJSON[:22] + clippedChars(1677, 1721) + wideJSON[1699:],
				clippedItems(1, 3),
				wideJSON[:22] + clippedChars(1677, 1721) + wideJSON[1699:],
			}},
		},
		{
			name:   "keeps no item as text of less than 100 characters",
			cfg:    tooloutputclipping.Config{MaxChars: 257},
			result: map[string]any{"rows": []any{wide, wide, wide}},
			want:   map[string]any{"rows": []any{clippedItems(3, 3)}},
		},
		{
			name:   "clips a Go value as its JSON",
			cfg:    tooloutputclipping.Config{MaxChars: 120},
			result: map[string]any{"result": []page{{URL: "a", Text: digits}}},
			want:   map[string]any{"result": []any{map[string]any{"url": "a", "text": digits[:19] + clippedChars(962, 1000) + digits[981:]}}},
		},
		{
			name:   "keeps the digits of a large integer",
			cfg:    tooloutputclipping.Config{MaxChars: 100},
			result: map[string]any{"id": int64(9007199254740993), "log": digits},
			want:   map[string]any{"id": json.Number("9007199254740993"), "log": digits[:10] + clippedChars(980, 1000) + digits[990:]},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := toJSON(t, tc.result)
			// There is an artifact service, but nothing asks the plugin to use it.
			ctx := toolContext(t, artifactsIn(artifact.InMemoryService()), "call-1")
			got := afterTool(t, ctx, tc.cfg, "search", tc.result, nil)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("clipped result mismatch (-want +got):\n%s", diff)
			}
			if n := chars(t, got); n > tc.cfg.MaxChars {
				t.Errorf("clipped result takes %d characters, want at most %d", n, tc.cfg.MaxChars)
			}
			if after := toJSON(t, tc.result); after != before {
				t.Error("the tool's own result was changed")
			}
		})
	}
}

// ADK takes a Go error under "error" for the error of the call. Its JSON says
// nothing about it.
func TestKeepsGoErrorInResult(t *testing.T) {
	callErr := errors.New("quota exceeded")
	for name, result := range map[string]map[string]any{
		"result with a clipped field": {"error": callErr, "log": digits},
		"preview":                     manyFields("error", callErr),
	} {
		got := afterTool(t, toolContext(t, nil, "call-1"), tooloutputclipping.Config{MaxChars: 300}, "search", result, nil)
		if got["error"] != callErr {
			t.Errorf("%s: error = %#v, want the tool's error value", name, got["error"])
		}
	}
}

// An item that does not fit ends what is kept at its end of the list. Only
// HeadTail then goes on at the other end.
func TestClipListAtLongItem(t *testing.T) {
	result := map[string]any{"rows": []any{"row_0000", rows(5), "row_0001"}}
	for strategy, want := range map[tooloutputclipping.Strategy][]any{
		tooloutputclipping.StrategyHead:     {"row_0000", clippedItems(2, 3)},
		tooloutputclipping.StrategyTail:     {clippedItems(2, 3), "row_0001"},
		tooloutputclipping.StrategyHeadTail: {"row_0000", clippedItems(1, 3), "row_0001"},
	} {
		cfg := tooloutputclipping.Config{MaxChars: 79, Strategy: strategy}
		got := afterTool(t, toolContext(t, nil, "call-1"), cfg, "search", result, nil)
		if diff := cmp.Diff(map[string]any{"rows": want}, got); diff != "" {
			t.Errorf("%s: clipped result mismatch (-want +got):\n%s", strategy, diff)
		}
	}
}

// A result with more fields than MaxChars has room for cannot be cut field by
// field, so the model gets the ends of its JSON instead.
func TestPreview(t *testing.T) {
	result := manyFields("status", "ok ✓")
	result["isError"], result["is_error"], result["error"] = true, false, nil
	result["error_message"] = digits // too long
	full := []rune(toJSON(t, result))

	got := afterTool(t, toolContext(t, nil, "call-1"), tooloutputclipping.Config{MaxChars: 400}, "search", result, nil)

	want := map[string]any{
		"clipped": true, "original_chars": 8471, "status": "ok ✓", "isError": true, "is_error": false, "error": nil,
		"output": string(full[:109]) + clippedChars(8252, 8471) + string(full[8361:]),
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("preview mismatch (-want +got):\n%s", diff)
	}
}

// encoding/json writes the number 1e999 but does not read it, so there is
// nothing to cut field by field.
func TestPreviewOfNumberOutOfRange(t *testing.T) {
	result := map[string]any{"status": "ok", "log": digits, "n": json.Number("1e999")}
	cfg := tooloutputclipping.Config{MaxChars: 200, Strategy: tooloutputclipping.StrategyHead}
	got := afterTool(t, toolContext(t, nil, "call-1"), cfg, "search", result, nil)
	want := map[string]any{"clipped": true, "original_chars": 1034, "status": "ok", "output": toJSON(t, result)[:85] + clippedChars(949, 1034)}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("preview mismatch (-want +got):\n%s", diff)
	}
}

// manyFields returns a result that only a preview can shorten, with one more
// field.
func manyFields(name string, value any) map[string]any {
	result := map[string]any{name: value}
	for i := range 500 {
		result[fmt.Sprintf("key_%04d", i)] = i
	}
	return result
}

// The fields that say how the call went stay in the preview, unless they are
// long themselves.
func TestPreviewKeepsShortStatusFields(t *testing.T) {
	for _, name := range []string{"status", "error", "error_message", "isError", "is_error"} {
		for size, want := range map[int]bool{256: true, 257: false} {
			result := manyFields(name, strings.Repeat("é", size-len(`""`)))
			got := afterTool(t, toolContext(t, nil, "call-1"), tooloutputclipping.Config{MaxChars: 1000}, "search", result, nil)
			if _, ok := got[name]; ok != want {
				t.Errorf("preview has a %s of %d characters = %v, want %v", name, size, ok, want)
			}
		}
	}
}

// A status field is left out of the preview rather than pushing it over
// MaxChars. They go in the order of names.
func TestPreviewLeavesOutStatusFieldWithoutRoom(t *testing.T) {
	names := []string{"status", "error", "error_message", "isError", "is_error"}
	result := manyFields("status", "")
	for _, name := range names {
		result[name] = strings.Repeat("s", 60)
	}
	for _, tc := range []struct {
		maxChars int
		want     []string
	}{
		// {"clipped":true,"original_chars":7760,"output":"..."} takes 53
		// characters, and the fields take 72, 71, 79, 73 and 74.
		{422, names},
		{421, names[:4]},
		{275, names[:3]},
		{274, []string{"status", "error", "isError"}},
		{211, names[:2]},
		{125, names[:1]},
		{124, []string{"error"}},
	} {
		got := afterTool(t, toolContext(t, nil, "call-1"), tooloutputclipping.Config{MaxChars: tc.maxChars}, "search", result, nil)
		kept := slices.DeleteFunc(slices.Clone(names), func(name string) bool { return got[name] == nil })
		if diff := cmp.Diff(tc.want, kept); diff != "" {
			t.Errorf("MaxChars %d: status fields in the preview mismatch (-want +got):\n%s", tc.maxChars, diff)
		}
		if n := chars(t, got); n > tc.maxChars {
			t.Errorf("MaxChars %d: preview takes %d characters", tc.maxChars, n)
		}
	}
}

// ADK reports a failed call to the model as the text of its error under
// "error" and nothing else, and model/anthropicmodel takes only that for a
// failure. So the text names the artifact, and a Go error stays an error.
func TestClipsLongError(t *testing.T) {
	const hint = "\nFull output saved to artifact 'clipped_search_call-1.json'. Use an artifact tool to inspect it if needed."
	for _, tc := range []struct {
		cfg  tooloutputclipping.Config
		err  error
		want string
	}{
		{tooloutputclipping.Config{MaxChars: 100, Strategy: tooloutputclipping.StrategyTail}, errors.New(digits), clippedChars(960, 1000) + digits[960:]},
		{tooloutputclipping.Config{MaxChars: 400, SaveToArtifact: true}, errortype.With(errors.New(digits), "QUOTA"), digits[:116] + clippedChars(767, 1000) + digits[883:] + hint},
	} {
		artifacts := artifactsIn(artifact.InMemoryService())
		ctx := toolContext(t, artifacts, "call-1")
		result := map[string]any{"error": digits}
		got := afterTool(t, ctx, tc.cfg, "search", result, nil)
		if diff := cmp.Diff(map[string]any{"error": tc.want}, got); diff != "" {
			t.Errorf("MaxChars %d: clipped error result mismatch (-want +got):\n%s", tc.cfg.MaxChars, diff)
		}
		if result["error"] != digits {
			t.Errorf("MaxChars %d: the tool's own result was changed", tc.cfg.MaxChars)
		}
		if n := chars(t, got); n != tc.cfg.MaxChars {
			t.Errorf("clipped error result takes %d characters, want all of %d", n, tc.cfg.MaxChars)
		}

		got, err := newPlugin(t, tc.cfg).AfterToolCallback()(ctx, namedTool("search"), nil, map[string]any{"rows": 1}, tc.err)
		if got != nil || !errors.Is(err, tc.err) {
			t.Fatalf("MaxChars %d: AfterToolCallback() = %v, %v, want no result and an error that wraps the tool's", tc.cfg.MaxChars, got, err)
		}
		if diff := cmp.Diff(tc.want, err.Error()); diff != "" {
			t.Errorf("MaxChars %d: text of the error mismatch (-want +got):\n%s", tc.cfg.MaxChars, diff)
		}
		if got, want := errortype.Attribute(err), errortype.Attribute(tc.err); got != want {
			t.Errorf("MaxChars %d: type of the error in telemetry = %v, want %v", tc.cfg.MaxChars, got, want)
		}
		if tc.cfg.SaveToArtifact {
			saved, err := artifacts.Load(t.Context(), "clipped_search_call-1.json")
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(`{"error":"`+digits+`"}`, saved.Part.Text); diff != "" {
				t.Errorf("artifact mismatch (-want +got):\n%s", diff)
			}
		}
	}
}

// ADK reads back the results of these tools, but not their errors.
func TestClipsLongErrorOfADKTool(t *testing.T) {
	callback := newPlugin(t, tooloutputclipping.Config{MaxChars: 100}).AfterToolCallback()
	for _, name := range []string{"set_model_response", "load_artifacts"} {
		_, err := callback(toolContext(t, nil, "call-1"), namedTool(name), nil, nil, errors.New(digits))
		if err == nil || !strings.Contains(err.Error(), "[clipped ") {
			t.Errorf("AfterToolCallback() for a failed call of %s returned the error %v, want a clipped one", name, err)
		}
	}
}

func artifactsIn(svc artifact.Service) agent.Artifacts {
	return &artifactinternal.Artifacts{Service: svc, AppName: "app", UserID: "user", SessionID: "session"}
}

func TestSaveToArtifact(t *testing.T) {
	artifacts := artifactsIn(artifact.InMemoryService())
	ctx := toolContext(t, artifacts, "call-1")
	// The artifact has every digit of id, which a float64 does not hold.
	result := map[string]any{"status": "ok", "log": digits + "<&>", "id": json.Number("123456789012345.123456789")}

	got := afterTool(t, ctx, tooloutputclipping.Config{MaxChars: 400, SaveToArtifact: true}, "search", result, nil)

	const name = "clipped_search_call-1.json"
	want := map[string]any{
		"status":            "ok",
		"log":               got["log"],
		"id":                123456789012345.123456789,
		"_clipped_artifact": name,
		"_clipped_hint":     "Full output saved to artifact '" + name + "'. Use an artifact tool to inspect it if needed.",
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("clipped result mismatch (-want +got):\n%s", diff)
	}
	if n := chars(t, got); n != 400 {
		t.Errorf("clipped result takes %d characters, want all of 400", n)
	}
	saved, err := artifacts.Load(t.Context(), name)
	if err != nil {
		t.Fatalf("Load(%q) error = %v", name, err)
	}
	if diff := cmp.Diff(genai.NewPartFromText(toJSON(t, result)), saved.Part); diff != "" {
		t.Errorf("artifact mismatch (-want +got):\n%s", diff)
	}
}

// Config.MaxChars says how much longer than a low MaxChars a clipped result can
// get. The most the plugin adds is a preview that names an artifact. With 700,
// that leaves room for one of the two status fields.
func TestLowMaxChars(t *testing.T) {
	ctx := toolContext(t, artifactsIn(artifact.InMemoryService()), strings.Repeat("c", 48))
	result := manyFields("status", strings.Repeat("s", 200))
	result["error_message"] = strings.Repeat("e", 200)
	for _, maxChars := range []int{1, 200, 400, 450, 700} {
		cfg := tooloutputclipping.Config{MaxChars: maxChars, SaveToArtifact: true}
		got := afterTool(t, ctx, cfg, strings.Repeat("t", 64), result, nil)
		if n := chars(t, got); n > max(maxChars, 450) || got["_clipped_artifact"] == nil {
			t.Fatalf("MaxChars %d: clipped result takes %d characters: %v", maxChars, n, got)
		}
	}
}

func TestArtifactName(t *testing.T) {
	for _, tc := range []struct{ name, tool, callID, want string }{
		{"unsafe characters", "/docs//read.page", "call:1/2/", "clipped_docs_read.page_call_1_2.json"},
		{"nothing but unsafe characters", "日本", "call-1", "clipped_tool_call-1.json"},
		{
			// The hashes keep two long names with the same start apart.
			"long names", "a/" + strings.Repeat("t", 64), strings.Repeat("c", 49),
			"clipped_a_" + strings.Repeat("t", 53) + "_926f6b02_" + strings.Repeat("c", 39) + "_89ae78f6.json",
		},
		{
			"longest names kept whole", strings.Repeat("T", 64), strings.Repeat("C", 48),
			"clipped_" + strings.Repeat("T", 64) + "_" + strings.Repeat("C", 48) + ".json",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := toolContext(t, artifactsIn(artifact.InMemoryService()), tc.callID)
			got := afterTool(t, ctx, tooloutputclipping.Config{MaxChars: 600, SaveToArtifact: true}, tc.tool, map[string]any{"log": digits}, nil)
			if got["_clipped_artifact"] != tc.want {
				t.Errorf("artifact name = %v, want %q", got["_clipped_artifact"], tc.want)
			}
		})
	}
}

type failingArtifacts struct{ agent.Artifacts }

func (failingArtifacts) Save(context.Context, string, *genai.Part) (*artifact.SaveResponse, error) {
	return nil, fmt.Errorf("save: %w", &fs.PathError{Op: "write", Path: "app/user-1/session-1", Err: errors.New("no space for user-1")})
}

// A result whose artifact cannot be saved is still clipped, but without
// pointing the model to an artifact that is not there.
func TestArtifactNotSaved(t *testing.T) {
	const kib = 1 << 10
	for _, tc := range []struct {
		name      string
		artifacts agent.Artifacts
		size      int // of the result's JSON in bytes
		maxBytes  int
		wantLog   string // empty if the artifact is saved
	}{
		{"no artifact service", nil, kib, 0, "no artifact service"},
		{"failing artifact service", failingArtifacts{}, kib, 0, "artifact service error of type *errors.errorString"},
		{"larger than MaxArtifactBytes", artifactsIn(artifact.InMemoryService()), kib + 1, kib, "MaxArtifactBytes"},
		{"larger than the default of 20 MiB", artifactsIn(artifact.InMemoryService()), 20*kib*kib + 1, 0, "MaxArtifactBytes"},
		{"exactly the default of 20 MiB", artifactsIn(artifact.InMemoryService()), 20 * kib * kib, 0, ""},
		{"no limit", artifactsIn(artifact.InMemoryService()), 20*kib*kib + 1, -1, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.size - len(`{"log":""}`)
			result := map[string]any{"log": strings.Repeat("é", n/2) + strings.Repeat("a", n%2)}
			var log bytes.Buffer
			cfg := tooloutputclipping.Config{
				MaxChars: 400, SaveToArtifact: true, MaxArtifactBytes: tc.maxBytes,
				Logger: slog.New(slog.NewJSONHandler(&log, nil)),
			}
			got := afterTool(t, toolContext(t, tc.artifacts, "call-1"), cfg, "search", result, nil)
			if s, _ := got["log"].(string); !strings.Contains(s, "[clipped ") {
				t.Errorf("log = %q, want it clipped", s)
			}
			if tc.wantLog == "" {
				if got["_clipped_artifact"] == nil || log.Len() != 0 {
					t.Errorf("artifact = %v, log = %s, want an artifact and no record", got["_clipped_artifact"], &log)
				}
				return
			}
			if len(got) != 1 {
				t.Errorf("clipped result has fields other than log: %v", got)
			}
			var record struct {
				Level, Tool, Error string
				CallID             string `json:"function_call_id"`
			}
			if err := json.Unmarshal(log.Bytes(), &record); err != nil {
				t.Fatalf("log = %q, want one record: %v", &log, err)
			}
			if record.Level != "WARN" || record.Tool != "search" || record.CallID != "call-1" || !strings.Contains(record.Error, tc.wantLog) {
				t.Errorf("record = %+v, want a warning about %q for call-1 of search", record, tc.wantLog)
			}
			if strings.Contains(log.String(), "user-1") {
				t.Errorf("log has the path from the artifact service's error: %s", &log)
			}
		})
	}
}

// contextRecorder is an artifact service that fails and a log handler. It keeps
// the contexts that it gets.
type contextRecorder struct {
	agent.Artifacts
	slog.Handler
	contexts []context.Context
}

func (r *contextRecorder) Save(ctx context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
	r.contexts = append(r.contexts, ctx)
	return nil, errors.New("disk full")
}

func (r *contextRecorder) Handle(ctx context.Context, _ slog.Record) error {
	r.contexts = append(r.contexts, ctx)
	return nil
}

// The artifact service and the logger get the context of the call, which can
// have a deadline and a trace.
func TestPassesContextOn(t *testing.T) {
	recorder := &contextRecorder{Handler: slog.NewTextHandler(io.Discard, nil)}
	ctx := toolContext(t, recorder, "call-1")
	cfg := tooloutputclipping.Config{MaxChars: 100, SaveToArtifact: true, Logger: slog.New(recorder)}
	afterTool(t, ctx, cfg, "search", map[string]any{"log": digits}, nil)
	if want := []context.Context{ctx, ctx}; !slices.Equal(want, recorder.contexts) {
		t.Errorf("Save and Handle got the contexts %v, want that of the call twice", recorder.contexts)
	}
}

func TestArtifactNotSavedWithoutLogger(t *testing.T) {
	cfg := tooloutputclipping.Config{MaxChars: 100, SaveToArtifact: true}
	got := afterTool(t, toolContext(t, nil, "call-1"), cfg, "search", map[string]any{"log": digits}, nil)
	want := map[string]any{"log": digits[:21] + clippedChars(958, 1000) + digits[979:]}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("clipped result mismatch (-want +got):\n%s", diff)
	}
}

// newTool returns a tool that answers every call with result and err.
func newTool(t *testing.T, name string, result map[string]any, err error) tool.Tool {
	t.Helper()
	tl, newErr := functiontool.New(functiontool.Config{Name: name, Description: "Returns a fixed result."},
		func(agent.Context, struct{}) (map[string]any, error) { return result, err })
	if newErr != nil {
		t.Fatal(newErr)
	}
	return tl
}

func functionCalls(calls ...*genai.FunctionCall) *genai.Content {
	c := &genai.Content{Role: genai.RoleModel}
	for _, call := range calls {
		c.Parts = append(c.Parts, &genai.Part{FunctionCall: call})
	}
	return c
}

// run runs one turn of an agent with plugins and returns the events it stored
// in the session.
func run(t *testing.T, agentCfg llmagent.Config, plugins ...*plugin.Plugin) []*session.Event {
	t.Helper()
	agentCfg.Name = "agent"
	a, err := llmagent.New(agentCfg)
	if err != nil {
		t.Fatal(err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName: "app", Agent: a, SessionService: sessions, ArtifactService: artifact.InMemoryService(),
		AutoCreateSession: true, PluginConfig: runner.PluginConfig{Plugins: plugins},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := testutil.CollectEvents(r.Run(t.Context(), "user", "session", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{})); err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	resp, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "user", SessionID: "session"})
	if err != nil {
		t.Fatal(err)
	}
	var events []*session.Event
	for ev := range resp.Session.Events().All() {
		events = append(events, ev)
	}
	return events
}

// Parallel calls are clipped before the session and the model get their
// results, and load_artifacts gets the model the full result back.
func TestRunnerClipsParallelCalls(t *testing.T) {
	logs := map[string]any{"status": "ok", "log": digits}
	model := &testutil.MockModel{Responses: []*genai.Content{
		functionCalls(
			&genai.FunctionCall{ID: "call-1", Name: "fetch_log"},
			&genai.FunctionCall{ID: "call-2", Name: "run_tests"},
		),
		functionCalls(&genai.FunctionCall{ID: "call-3", Name: "load_artifacts", Args: map[string]any{
			"artifact_names": []any{"clipped_fetch_log_call-1.json"},
		}}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	events := run(t, llmagent.Config{Model: model, Tools: []tool.Tool{
		newTool(t, "fetch_log", logs, nil),
		newTool(t, "run_tests", nil, errors.New("FAIL "+digits)),
		loadartifactstool.New(),
	}}, newPlugin(t, tooloutputclipping.Config{MaxChars: 400, SaveToArtifact: true}))

	stored := events[2]
	if n := len(stored.Content.Parts); n != 2 {
		t.Fatalf("event after the calls has %d parts, want 2", n)
	}
	for i, field := range []string{"log", "error"} {
		response := stored.Content.Parts[i].FunctionResponse.Response
		if text, _ := response[field].(string); !strings.Contains(text, "[clipped ") {
			t.Errorf("stored response %d has %s = %q, want it clipped", i, field, text)
		}
		if n := chars(t, response); n > 400 {
			t.Errorf("stored response %d takes %d characters, want at most 400", i, n)
		}
	}
	if failed := stored.Content.Parts[1].FunctionResponse.Response; len(failed) != 1 {
		t.Errorf("stored response of the failed call = %v, want only an error", failed)
	}
	wantDelta := map[string]int64{"clipped_fetch_log_call-1.json": 0, "clipped_run_tests_call-2.json": 0}
	if diff := cmp.Diff(wantDelta, stored.Actions.ArtifactDelta); diff != "" {
		t.Errorf("ArtifactDelta mismatch (-want +got):\n%s", diff)
	}
	sent := model.Requests[1].Contents
	if diff := cmp.Diff(stored.Content.Parts, sent[len(sent)-1].Parts); diff != "" {
		t.Errorf("responses sent to the model differ from the stored ones (-stored +sent):\n%s", diff)
	}
	loaded := model.Requests[2].Contents
	if got, want := loaded[len(loaded)-1].Parts[1].Text, toJSON(t, logs); got != want {
		t.Errorf("load_artifacts gave the model %q, want %q", got, want)
	}
}

// ADK makes an agent's structured answer from the result of the
// set_model_response tool, so clipping that would corrupt the answer. The error
// for an answer that does not fit the schema goes back to the model with the
// wrong value in it, so that is clipped.
func TestRunnerKeepsStructuredAnswer(t *testing.T) {
	answer := map[string]any{"summary": digits}
	model := &testutil.MockModel{Responses: []*genai.Content{
		functionCalls(&genai.FunctionCall{ID: "call-1", Name: "set_model_response", Args: map[string]any{"summary": rows(100)}}),
		functionCalls(&genai.FunctionCall{ID: "call-2", Name: "set_model_response", Args: answer}),
	}}
	events := run(t, llmagent.Config{
		Model: model,
		Tools: []tool.Tool{newTool(t, "fetch_log", nil, nil)},
		OutputSchema: &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{
			"summary": {Type: genai.TypeString},
		}},
	}, newPlugin(t, tooloutputclipping.Config{MaxChars: 100}))

	sent := model.Requests[1].Contents
	rejected := sent[len(sent)-1].Parts[0].FunctionResponse.Response
	if text, _ := rejected["error"].(string); !strings.Contains(text, "[clipped ") {
		t.Errorf("model got %v for the rejected answer, want a clipped error", rejected)
	}
	if n := chars(t, rejected); n > 100 {
		t.Errorf("error of the rejected answer takes %d characters, want at most 100", n)
	}
	if got, want := events[len(events)-1].Content.Parts[0].Text, toJSON(t, answer); got != want {
		t.Errorf("answer = %q, want %q", got, want)
	}
}

// redactedError has another text than the error it wraps.
type redactedError struct {
	text string
	err  error
}

func (e *redactedError) Error() string { return e.text }
func (e *redactedError) Unwrap() error { return e.err }

// The callback from the package comment redacts every outcome of a call and what
// the artifacts have, and ADK still keeps a panic from the model.
func TestRunnerRedactsAndClips(t *testing.T) {
	redact := func(result map[string]any, err error) (map[string]any, error) {
		if err != nil {
			return nil, &redactedError{strings.ReplaceAll(err.Error(), "hunter2", "***"), err}
		}
		redacted := maps.Clone(result)
		if text, ok := result["text"].(string); ok {
			redacted["text"] = strings.ReplaceAll(text, "hunter2", "***")
		}
		return redacted, nil
	}
	p := newPlugin(t, tooloutputclipping.Config{MaxChars: 400, SaveToArtifact: true})
	redactAndClip := func(ctx agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
		result, err = redact(result, err)
		if clipped, clippedErr := p.AfterToolCallback()(ctx, t, args, result, err); clipped != nil || clippedErr != nil {
			return clipped, clippedErr
		}
		return result, err
	}
	model := &testutil.MockModel{Responses: []*genai.Content{
		functionCalls(
			&genai.FunctionCall{ID: "call-1", Name: "short"},
			&genai.FunctionCall{ID: "call-2", Name: "long"},
			&genai.FunctionCall{ID: "call-3", Name: "short_error"},
			&genai.FunctionCall{ID: "call-4", Name: "long_error"},
			&genai.FunctionCall{ID: "call-5", Name: "panic"},
		),
		functionCalls(&genai.FunctionCall{ID: "call-6", Name: "load_artifacts", Args: map[string]any{
			"artifact_names": []any{"clipped_long_call-2.json", "clipped_long_error_call-4.json"},
		}}),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	run(t, llmagent.Config{
		Model: model,
		Tools: []tool.Tool{
			newTool(t, "short", map[string]any{"text": "hunter2"}, nil),
			newTool(t, "long", map[string]any{"text": "hunter2" + digits}, nil),
			newTool(t, "short_error", nil, errors.New("hunter2")),
			newTool(t, "long_error", nil, errors.New("hunter2"+digits)),
			newTool(t, "panic", nil, toolinternal.NewPanicError("panic", "hunter2", nil)),
			loadartifactstool.New(),
		},
		AfterToolCallbacks: []llmagent.AfterToolCallback{redactAndClip},
	})

	// The last request has the five outcomes and the two artifacts.
	sent := toJSON(t, model.Requests[2].Contents)
	for text, want := range map[string]int{"hunter2": 0, "***": 6, "[clipped ": 2, "***" + digits: 2, "internal error": 1} {
		if got := strings.Count(sent, text); got != want {
			t.Errorf("the model got %.12q %d times, want %d", text, got, want)
		}
	}
}

// objectSeed returns a JSON object with n fields of value 0.
func objectSeed(n int) string {
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, `,"field_%02d":0`, i)
	}
	return "{" + b.String()[1:] + "}"
}

// FuzzClip pins what holds for every result, however its JSON nests. 512 is
// more than the fixed fields of the longest preview take.
func FuzzClip(f *testing.F) {
	for _, seed := range []string{
		`{}`,
		`{"log":"` + strings.Repeat("a", 3000) + `"}`,
		`{"log":"` + strings.Repeat(`\"\\\n\u0001\u2028`, 300) + `"}`,
		`{"log":"` + strings.Repeat("🙂é", 800) + `","status":"ok"}`,
		`{"rows":[` + strings.Repeat(`{"id":1,"name":"abc"},`, 200) + `null]}`,
		`{"rows":[` + strings.Repeat(`12345678901234567890,`, 200) + `true]}`,
		`{"a":` + strings.Repeat("[", 700) + `"` + strings.Repeat("deep", 200) + `"` + strings.Repeat("]", 700) + `}`,
		`{"a":` + strings.Repeat(`{"k":`, 300) + `"` + strings.Repeat("deep", 200) + `"` + strings.Repeat("}", 300) + `}`,
		`{"` + strings.Repeat("long key ", 200) + `":1}`,
		strings.ReplaceAll(`{"a":"$","b":"$","c":"$","d":"$","e":"$","f":"$","g":"$","h":"$"}`, "$", strings.Repeat("same", 75)),
		`{"rows":[` + objectSeed(80) + `,` + objectSeed(80) + `,` + objectSeed(80) + `]}`,
		strings.ReplaceAll(objectSeed(30), ":0", `:"`+strings.Repeat("same", 75)+`"`),
		`{` + strings.Repeat(`"":0,`, 3) + `"error":"` + strings.Repeat("e", 900) + `","status":"` + strings.Repeat("s", 200) + `"}`,
	} {
		for _, strategy := range []string{"head_tail", "head", "tail"} {
			f.Add(seed, strategy, uint16(0), false)
			f.Add(seed, strategy, uint16(100), true)
		}
	}
	f.Fuzz(func(t *testing.T, doc, strategy string, extra uint16, save bool) {
		var result map[string]any
		if json.Unmarshal([]byte(doc), &result) != nil {
			t.Skip("not a JSON object")
		}
		cfg := tooloutputclipping.Config{MaxChars: 512 + int(extra), Strategy: tooloutputclipping.Strategy(strategy), SaveToArtifact: save}
		if _, err := tooloutputclipping.New(cfg); err != nil {
			t.Skip("not a strategy")
		}
		ctx := toolContext(t, artifactsIn(artifact.InMemoryService()), "call-1")
		got := afterTool(t, ctx, cfg, strings.Repeat("long_tool_name", 10), result, nil)

		size := chars(t, result)
		if size <= cfg.MaxChars {
			if got != nil {
				t.Errorf("result of %d characters was clipped to %d", size, cfg.MaxChars)
			}
			return
		}
		if n := chars(t, got); got == nil || n > cfg.MaxChars {
			t.Errorf("result of %d characters became one of %d, want at most %d", size, n, cfg.MaxChars)
		}
		// Maps are visited in random order, which must not show in the result.
		if again := afterTool(t, ctx, cfg, strings.Repeat("long_tool_name", 10), result, nil); toJSON(t, again) != toJSON(t, got) {
			t.Error("clipping the same result twice gave two different results")
		}
	})
}
