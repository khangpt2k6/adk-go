// Command e2e asks a real model about a tool result that is too long for it,
// with and without the tooloutputclipping plugin.
package main

import (
	"context"
	"flag"
	"fmt"
	"iter"
	"log"
	"strings"
	"time"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/exp/tooloutputclipping"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/openaimodel"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
)

// counting reports how much text each request carries.
type counting struct {
	model.LLM
	start time.Time
}

func (c *counting) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	n := 0
	for _, content := range req.Contents {
		for _, p := range content.Parts {
			n += utf8.RuneCountInString(p.Text)
			if p.FunctionResponse != nil {
				n += utf8.RuneCountInString(fmt.Sprint(p.FunctionResponse.Response))
			}
		}
	}
	fmt.Printf("  [%4.0fs] model call: contents hold %d characters\n", time.Since(c.start).Seconds(), n)
	return c.LLM.GenerateContent(ctx, req, stream)
}

// buildLog returns a build log whose middle has the only mention of the
// flaky test and whose end has the error.
func buildLog(lines int) string {
	var b strings.Builder
	b.WriteString("build 4711 started on runner lynx-7\n")
	for i := range lines {
		if i == lines/2 {
			b.WriteString("WARNING retried flaky test TestOrchardSync 3 times\n")
		}
		fmt.Fprintf(&b, "ok   pkg/module%03d   0.%03ds\n", i, (i*37)%1000)
	}
	b.WriteString("FAIL pkg/billing: disk quota exceeded on /var/cache\nbuild 4711 failed\n")
	return b.String()
}

func main() {
	baseURL := flag.String("url", "http://127.0.0.1:11435/v1", "")
	name := flag.String("model", "", "")
	clip := flag.Int("clip", 0, "MaxChars, or 0 to run without the plugin")
	lines := flag.Int("lines", 400, "")
	ask := flag.String("ask", "", "")
	flag.Parse()
	ctx := context.Background()

	// The dummy key keeps the client from reading OPENAI_API_KEY.
	llm, err := openaimodel.NewModel(ctx, *name, &openaimodel.ClientConfig{APIKey: "local", BaseURL: *baseURL, API: openaimodel.APIChatCompletions})
	if err != nil {
		log.Fatal(err)
	}
	text := buildLog(*lines)
	fetch, err := functiontool.New(functiontool.Config{Name: "fetch_build_log", Description: "Returns the status and the log of a build."},
		func(agent.Context, struct {
			Build int `json:"build"`
		}) (map[string]any, error) {
			return map[string]any{"status": "failed", "log": text}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "ci_agent",
		Model: &counting{llm, time.Now()},
		Instruction: "You answer questions about CI builds in one short sentence. Use fetch_build_log to get a log. " +
			"If the answer is in a part of the log that was clipped, load the artifact that the result names with load_artifacts, and then answer.",
		Tools:                 []tool.Tool{fetch, loadartifactstool.New()},
		GenerateContentConfig: &genai.GenerateContentConfig{Temperature: genai.Ptr[float32](0)},
	})
	if err != nil {
		log.Fatal(err)
	}
	cfg := runner.Config{AppName: "ci", Agent: a, SessionService: session.InMemoryService(), ArtifactService: artifact.InMemoryService(), AutoCreateSession: true}
	if *clip > 0 {
		p, err := tooloutputclipping.New(tooloutputclipping.Config{MaxChars: *clip, SaveToArtifact: true, ToolNames: []string{"fetch_build_log"}})
		if err != nil {
			log.Fatal(err)
		}
		cfg.PluginConfig = runner.PluginConfig{Plugins: []*plugin.Plugin{p}}
	}
	r, err := runner.New(cfg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("log of %d characters, MaxChars %d\nuser: %s\n", len(text), *clip, *ask)
	for ev, err := range r.Run(ctx, "user", "session", genai.NewContentFromText(*ask, genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			switch {
			case p.FunctionCall != nil:
				fmt.Printf("  call %s(%v)\n", p.FunctionCall.Name, p.FunctionCall.Args)
			case p.FunctionResponse != nil:
				s := fmt.Sprint(p.FunctionResponse.Response)
				if n := utf8.RuneCountInString(s); n > 700 {
					i := strings.Index(s, "... [clipped")
					if i < 0 {
						s = s[:120] + fmt.Sprintf(" (%d characters in all)", n)
					} else {
						s = s[:120] + " (...) " + s[i-60:i+110] + " (...) " + s[len(s)-160:]
					}
				}
				fmt.Printf("  result of %s: %s\n", p.FunctionResponse.Name, strings.ReplaceAll(s, "\n", " | "))
			case p.Text != "" && !p.Thought:
				fmt.Printf("agent: %s\n", strings.TrimSpace(p.Text))
			}
		}
	}
}
