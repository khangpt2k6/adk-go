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

// Package tooloutputclipping provides a plugin that clips oversized tool
// results before they are stored in the session and sent to the model.
//
// One large result, such as a log file or a database dump, can fill the
// model's context window, and it is sent again with every later model call of
// the session. The plugin returned by [New] cuts such a result down to
// [Config.MaxChars] characters. Short fields stay whole, and long strings and
// lists get a marker where something was cut out:
//
//	{"status": "ok", "log": "BEGIN ... [clipped 180077 chars; original 200000 chars] ... END"}
//
// To use it, register it with the runner:
//
//	p, err := tooloutputclipping.New(tooloutputclipping.Config{SaveToArtifact: true})
//	if err != nil {
//		return err
//	}
//	r, err := runner.New(runner.Config{..., PluginConfig: runner.PluginConfig{Plugins: []*plugin.Plugin{p}}})
//
// With [Config.SaveToArtifact], the full result is saved as an artifact that
// the clipped result names, so an agent with the tool from loadartifactstool
// can still read all of it. That tool puts the whole artifact into the next
// model request, and the plugin does not clip it there.
//
// ADK stops at the first after-tool callback that returns a result. So when
// this plugin clips a result, the after-tool callbacks of the plugins
// registered after it, and those of the agent, do not run. Register it after
// the plugins that need to see every result, or results in full.
//
// It is a port of adk-python's ToolOutputClippingPlugin
// (src/google/adk/plugins/_tool_output_clipping_plugin.py).
//
// EXPERIMENTAL: this package is not yet stable API. Anything here may change or
// be removed in a later version without notice.
package tooloutputclipping

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"math"
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/tool"
)

// DefaultName is the plugin name used when [Config.Name] is empty.
const DefaultName = "tool_output_clipping_plugin"

// Strategy says which part of a long string or list is kept.
type Strategy string

const (
	// HeadTail keeps both ends and cuts out the middle. [Config.HeadRatio]
	// divides what is kept between them.
	HeadTail Strategy = "head_tail"
	// Head keeps the beginning.
	Head Strategy = "head"
	// Tail keeps the end.
	Tail Strategy = "tail"
)

// Config configures the plugin returned by [New]. The zero Config clips the
// results of all tools to 20,000 characters and keeps both ends.
type Config struct {
	// MaxChars is how many characters the JSON of a result may take. A longer
	// result is clipped, and a result within it is left alone. Zero means
	// 20,000.
	//
	// Characters are Unicode code points, and <, > and & count as one each,
	// although json.Marshal escapes them. What the plugin adds to a clipped
	// result counts too. That can take up to 450 characters, so with a lower
	// MaxChars a clipped result can be longer than MaxChars.
	MaxChars int

	// Strategy is which part of a long string or list to keep. Empty means
	// [HeadTail].
	Strategy Strategy

	// HeadRatio is how much of what [HeadTail] keeps is from the beginning.
	// It must be more than 0 and less than 1. Zero means 0.5.
	HeadRatio float64

	// ToolNames are the tools whose results are clipped. Empty means all of
	// them.
	ToolNames []string

	// ExcludedToolNames are tools whose results are not clipped, even if
	// ToolNames has them. Exclude a tool whose result is of no use in part,
	// such as one that returns base64, and a tool whose result is shown to
	// the user, such as an agenttool with SkipSummarization.
	//
	// ADK reads the results of set_model_response and load_artifacts back, so
	// those are never clipped.
	ExcludedToolNames []string

	// SaveToArtifact saves the full JSON of a result that is clipped as a text
	// artifact in the session. The clipped result then has the artifact's name
	// under "_clipped_artifact" and a note about it for the model under
	// "_clipped_hint". A result that cannot be saved is clipped without them.
	SaveToArtifact bool

	// MaxArtifactBytes is the size of the largest result that SaveToArtifact
	// saves. Zero means 20 MiB, and a negative value means no limit.
	MaxArtifactBytes int

	// Logger receives a WARN record when SaveToArtifact cannot save a result.
	// The record has the tool's name, the function call ID and the reason. It
	// has nothing from the result, and only the type of an error that the
	// artifact service returned. Nil records nothing.
	Logger *slog.Logger

	// Name is the plugin name. It defaults to [DefaultName].
	Name string
}

// New returns a plugin whose AfterToolCallback clips tool results as cfg
// describes. It does the same to the text of an error that a tool returns,
// which ADK gives the model as a result with the text under "error".
//
// A result with more fields than there is room for is replaced with a preview.
// The preview has the result's length under "original_chars", its status and
// error fields if they are short, and the ends of its JSON as text under
// "output".
//
// New returns an error if cfg.MaxChars is negative, cfg.Strategy is not one of
// this package's, or cfg.HeadRatio is out of range. The plugin is safe for
// concurrent use.
func New(cfg Config) (*plugin.Plugin, error) {
	cfg.MaxChars = cmp.Or(cfg.MaxChars, 20_000)
	cfg.Strategy = cmp.Or(cfg.Strategy, HeadTail)
	cfg.HeadRatio = cmp.Or(cfg.HeadRatio, 0.5)
	cfg.MaxArtifactBytes = cmp.Or(cfg.MaxArtifactBytes, 20<<20)
	if cfg.MaxChars < 0 {
		return nil, fmt.Errorf("tooloutputclipping: Config.MaxChars is negative: %d", cfg.MaxChars)
	}
	if !slices.Contains([]Strategy{HeadTail, Head, Tail}, cfg.Strategy) {
		return nil, fmt.Errorf("tooloutputclipping: Config.Strategy is unknown: %q", cfg.Strategy)
	}
	if cfg.HeadRatio <= 0 || cfg.HeadRatio >= 1 || math.IsNaN(cfg.HeadRatio) {
		return nil, fmt.Errorf("tooloutputclipping: Config.HeadRatio is not between 0 and 1: %v", cfg.HeadRatio)
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.DiscardHandler)
	}
	cfg.ToolNames = slices.Clone(cfg.ToolNames)
	// The flow makes the agent's structured answer from the result of
	// set_model_response, which adk-python keeps apart in the event's actions,
	// and load_artifacts finds the names to load in its own result. adk-python
	// excludes load_artifacts too, but only when it saves artifacts.
	cfg.ExcludedToolNames = append(slices.Clone(cfg.ExcludedToolNames), "set_model_response", "load_artifacts")

	c := clipper(cfg)
	return plugin.New(plugin.Config{Name: cmp.Or(cfg.Name, DefaultName), AfterToolCallback: c.afterTool})
}

// clipper is a [Config] with its defaults filled in.
type clipper Config

func (c *clipper) afterTool(ctx agent.Context, t tool.Tool, _, result map[string]any, err error) (map[string]any, error) {
	if slices.Contains(c.ExcludedToolNames, t.Name()) || len(c.ToolNames) > 0 && !slices.Contains(c.ToolNames, t.Name()) {
		return nil, nil
	}
	if err != nil {
		// adk-python does not run this callback for a tool that raised. But it
		// clips the error result of an MCP tool, which ADK Go's mcptoolset
		// returns as an error.
		text, _ := toolinternal.ModelErrorText(t.Name(), err)
		result = map[string]any{"error": text}
	}
	// A result can hold any Go value. What its JSON decodes to holds only
	// maps, slices, strings and values that are not worth cutting, and none of
	// it is shared with the tool.
	decoded, err := converters.ToMapStructure(result)
	if err != nil || len(decoded) == 0 {
		// JSON cannot hold the result after an error. Then there is nothing to
		// measure, and it is up to the flow what becomes of it.
		return nil, nil
	}
	full := encodeJSON(decoded)
	if utf8.RuneCountInString(full) <= c.MaxChars {
		return nil, nil
	}

	reference := c.saveArtifact(ctx, t.Name(), full)
	limit := c.MaxChars
	if reference != nil {
		limit -= jsonLen(reference) - 1 // its braces go, and a comma comes
	}
	clipped, chars := c.clipMap(measure(decoded).fields, limit)
	if chars > limit {
		return c.preview(decoded, full, reference), nil
	}
	maps.Copy(clipped, reference)
	return clipped, nil
}

// measured is a decoded JSON value whose parts are measured too, so that
// cutting it does not have to measure a nested part again at every level.
type measured struct {
	value  any
	chars  int                 // that value takes as JSON
	fields map[string]measured // if value is a map[string]any
	items  []measured          // if value is a []any
}

func measure(value any) measured {
	m := measured{value: value}
	switch value := value.(type) {
	case map[string]any:
		m.chars = 2 + max(len(value)-1, 0) // the braces and the commas
		m.fields = make(map[string]measured, len(value))
		for k, v := range value {
			m.fields[k] = measure(v)
			m.chars += jsonLen(k) + 1 + m.fields[k].chars // the colon
		}
	case []any:
		m.chars = 2 + max(len(value)-1, 0) // the brackets and the commas
		m.items = make([]measured, len(value))
		for i, v := range value {
			m.items[i] = measure(v)
			m.chars += m.items[i].chars
		}
	default:
		m.chars = jsonLen(value)
	}
	return m
}

// clip returns m's value cut to at most limit characters of JSON, and how many
// it takes. That can be more where limit has no room for a marker.
func (c *clipper) clip(m measured, limit int) (value any, chars int) {
	s, isString := m.value.(string)
	switch {
	case m.chars <= limit:
		return m.value, m.chars
	case isString:
		s = c.clipString(s, limit)
		return s, jsonLen(s)
	case len(m.fields) > 0:
		return c.clipMap(m.fields, limit)
	case len(m.items) > 0:
		return c.clipList(m.items, limit)
	default:
		return m.value, m.chars
	}
}

// clipMap cuts the values of a map. It goes from the smallest value to the
// largest and offers each an equal share of the room that is left, so short
// values stay whole and long ones use what the short ones do not need.
func (c *clipper) clipMap(fields map[string]measured, limit int) (map[string]any, int) {
	left := limit - 1 - len(fields) // the braces and the commas
	for k := range fields {
		left -= jsonLen(k) + 1 // the colon
	}
	keys := slices.SortedFunc(maps.Keys(fields), func(a, b string) int {
		return cmp.Or(cmp.Compare(fields[a].chars, fields[b].chars), strings.Compare(a, b))
	})
	out := make(map[string]any, len(fields))
	for i, k := range keys {
		value, chars := c.clip(fields[k], left/(len(keys)-i))
		out[k] = value
		left -= chars
	}
	return out, limit - left
}

// clipList cuts the items of a list and keeps as many as fit, from the ends
// that the strategy keeps. A marker takes the place of the others.
func (c *clipper) clipList(items []measured, limit int) ([]any, int) {
	marker := func(clipped int) string {
		return fmt.Sprintf("... [clipped %d items; original %d items] ...", clipped, len(items))
	}
	itemLimit := limit - 2 // the brackets
	if len(items) > 1 {
		// Two items of this size fit next to a marker, so a long item at one
		// end leaves room for the one at the other end. adk-python allows an
		// item half of limit, which leaves none.
		itemLimit = (limit - 4 - jsonLen(marker(len(items)))) / 2
	}

	var head, tail []any // tail starts with the last item
	chars := 1           // the brackets, less the comma that the last item lacks
	// Both ends can get to the same item. Cutting it twice would double the
	// work at every level of a nested list.
	cut := make(map[int]measured)
	take := func(end *[]any, next int) bool {
		item, ok := cut[next]
		if !ok {
			item.value, item.chars = c.clip(items[next], itemLimit)
			cut[next] = item
		}
		size := chars + item.chars + 1
		if clipped := len(items) - len(head) - len(tail) - 1; clipped > 0 {
			size += jsonLen(marker(clipped)) + 1
		}
		if size > limit {
			return false
		}
		*end = append(*end, item.value)
		chars += item.chars + 1
		return true
	}
	headOpen, tailOpen := c.Strategy != Tail, c.Strategy != Head
	for len(head)+len(tail) < len(items) && (headOpen || tailOpen) {
		wantHead, _ := c.split(len(head) + len(tail) + 1)
		if headOpen && (wantHead > len(head) || !tailOpen) {
			headOpen = take(&head, len(head))
		} else {
			tailOpen = take(&tail, len(items)-1-len(tail))
		}
	}

	if clipped := len(items) - len(head) - len(tail); clipped > 0 {
		head = append(head, marker(clipped))
		chars += jsonLen(marker(clipped)) + 1
	}
	slices.Reverse(tail)
	return append(head, tail...), chars
}

// clipString cuts s, which must be too long for limit.
func (c *clipper) clipString(s string, limit int) string {
	total := utf8.RuneCountInString(s)
	marker := func(kept int) string {
		return fmt.Sprintf("... [clipped %d chars; original %d chars] ...", total-kept, total)
	}
	if jsonLen(marker(0)) > limit {
		// adk-python cuts without a marker here, so the model cannot tell that
		// the value is not whole.
		const short = "..."
		if total <= len(short) {
			return s
		}
		marker = func(int) string { return short }
	}
	cut := func(kept int) string {
		head, tail := c.split(kept)
		return firstRunes(s, head) + marker(kept) + lastRunes(s, tail)
	}
	// Search for the first number of characters that is one too many. Each
	// takes at least one, so there is no need to look beyond limit.
	return cut(sort.Search(min(total, limit), func(i int) bool {
		return jsonLen(cut(i+1)) > limit
	}))
}

// split divides the number of characters or items to keep between the two
// ends.
func (c *clipper) split(kept int) (head, tail int) {
	switch c.Strategy {
	case Head:
		head = kept
	case Tail:
		head = 0
	default:
		head = min(max(int(float64(kept)*c.HeadRatio), 1), kept)
	}
	return head, kept - head
}

// preview returns what replaces a result that is still too long with all of
// its values cut, such as one with thousands of fields.
func (c *clipper) preview(result map[string]any, full string, reference map[string]any) map[string]any {
	const outputField = `,"output":`
	out := map[string]any{"clipped": true, "original_chars": utf8.RuneCountInString(full)}
	maps.Copy(out, reference)
	for _, k := range []string{"status", "error", "error_message", "isError"} {
		v, ok := result[k]
		if !ok || jsonLen(v) > 256 {
			continue
		}
		out[k] = v
		if jsonLen(out)+len(outputField+`"..."`) > c.MaxChars {
			delete(out, k)
		}
	}
	out["output"] = c.clipString(full, c.MaxChars-jsonLen(out)-len(outputField))
	return out
}

// saveArtifact saves the full JSON of a result if the plugin is configured to,
// and returns the fields that point the model to it. It returns nil if there
// is no artifact to point to.
func (c *clipper) saveArtifact(ctx agent.Context, toolName, full string) map[string]any {
	if !c.SaveToArtifact {
		return nil
	}
	name := fmt.Sprintf("clipped_%s_%s.json", fileNamePart(toolName, 64), fileNamePart(ctx.FunctionCallID(), 48))
	var err error
	switch artifacts := ctx.Artifacts(); {
	case artifacts == nil:
		err = errors.New("no artifact service is configured")
	case c.MaxArtifactBytes >= 0 && len(full) > c.MaxArtifactBytes:
		err = fmt.Errorf("result of %d bytes is larger than Config.MaxArtifactBytes (%d)", len(full), c.MaxArtifactBytes)
	default:
		// adk-python saves an application/json blob, which its load_artifacts
		// turns into text for the model. ADK Go's load_artifacts gives the
		// model the part as it was saved, so it has to be text already.
		if _, saveErr := artifacts.Save(ctx, name, genai.NewPartFromText(full)); saveErr != nil {
			// A service can write the path of the artifact into its error, and
			// that has the IDs of the user and the session.
			err = fmt.Errorf("artifact service error of type %T", innermost(saveErr))
		}
	}
	if err != nil {
		// Failing the call instead would lose the outcome of a tool that has
		// already run.
		c.Logger.WarnContext(ctx, "full tool output not saved as an artifact",
			"tool", toolName, "function_call_id", ctx.FunctionCallID(), "error", err)
		return nil
	}
	return map[string]any{
		"_clipped_artifact": name,
		"_clipped_hint":     fmt.Sprintf("Full output saved to artifact '%s'. Use an artifact tool to inspect it if needed.", name),
	}
}

func innermost(err error) error {
	for errors.Unwrap(err) != nil {
		err = errors.Unwrap(err)
	}
	return err
}

var unsafeInFileName = regexp.MustCompile(`[^A-Za-z0-9_.-]+`)

// fileNamePart returns s with the characters replaced that are not safe in a
// file name. If that is longer than maxLen, a hash of s replaces its end.
func fileNamePart(s string, maxLen int) string {
	safe := strings.Trim(unsafeInFileName.ReplaceAllString(s, "_"), "_")
	if len(safe) > maxLen {
		sum := sha256.Sum256([]byte(s))
		hash := "_" + hex.EncodeToString(sum[:4])
		safe = safe[:maxLen-len(hash)] + hash
	}
	return cmp.Or(safe, "tool")
}

// jsonLen returns how many characters v, a decoded JSON value, takes as JSON.
func jsonLen(v any) int {
	return utf8.RuneCountInString(encodeJSON(v))
}

// encodeJSON returns v, a decoded JSON value, as JSON. Unlike json.Marshal it
// does not escape <, > and &, which would make the text harder to read for the
// model.
func encodeJSON(v any) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v) // cannot fail for a decoded JSON value
	return strings.TrimSuffix(b.String(), "\n")
}

func firstRunes(s string, n int) string {
	for i := range s {
		if n == 0 {
			return s[:i]
		}
		n--
	}
	return s
}

func lastRunes(s string, n int) string {
	start := len(s)
	for ; n > 0; n-- {
		_, size := utf8.DecodeLastRuneInString(s[:start])
		start -= size
	}
	return s[start:]
}
