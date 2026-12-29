// Command e2e asks a real model about a long tool result, with and without the
// tooloutputclipping plugin. It asks two questions in a session, and does that
// several times.
package main

import (
	"context"
	"flag"
	"fmt"
	"iter"
	"log"
	"slices"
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

// counting records how much text each request carries.
type counting struct {
	model.LLM
	start time.Time
	sizes []int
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
	c.sizes = append(c.sizes, n)
	fmt.Printf("  [%4.0fs] model call: contents hold %d characters\n", time.Since(c.start).Seconds(), n)
	return c.LLM.GenerateContent(ctx, req, stream)
}

// stats counts what happened when the same question was asked several times.
type stats struct {
	asked, right, loaded, failed int
	first, all                   int // characters in the first request, and in all of them
}

func (s *stats) add(answer, want string, tools []string, sizes []int, err error) {
	s.asked++
	switch {
	case err != nil:
		s.failed++
	case strings.Contains(answer, want):
		s.right++
	}
	if slices.Contains(tools, "load_artifacts") {
		s.loaded++
	}
	for i, n := range sizes {
		if i == 0 {
			s.first += n
		}
		s.all += n
	}
}

// String has the averages of the characters.
func (s *stats) String() string {
	return fmt.Sprintf("asked=%d right=%d loaded=%d failed=%d first=%d all=%d", s.asked, s.right, s.loaded, s.failed, s.first/s.asked, s.all/s.asked)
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
	question := flag.String("ask", "", "")
	want := flag.String("want", "", "text that a right answer has")
	then := flag.String("then", "", "a second question in the same session")
	wantThen := flag.String("wantthen", "", "text that a right answer to it has")
	runs := flag.Int("runs", 1, "")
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
	counted := &counting{LLM: llm}
	instruction := "You answer questions about CI builds in one short sentence. Use fetch_build_log to get a log."
	tools := []tool.Tool{fetch}
	var plugins []*plugin.Plugin
	if *clip > 0 {
		p, err := tooloutputclipping.New(tooloutputclipping.Config{MaxChars: *clip, SaveToArtifact: true, ToolNames: []string{"fetch_build_log"}})
		if err != nil {
			log.Fatal(err)
		}
		plugins = append(plugins, p)
		tools = append(tools, loadartifactstool.New())
		instruction += " If the answer is in a part of the log that was clipped, load the artifact that the result names with load_artifacts, and then answer."
	}
	a, err := llmagent.New(llmagent.Config{
		Name:                  "ci_agent",
		Model:                 counted,
		Instruction:           instruction,
		Tools:                 tools,
		GenerateContentConfig: &genai.GenerateContentConfig{Temperature: genai.Ptr[float32](0)},
	})
	if err != nil {
		log.Fatal(err)
	}
	cfg := runner.Config{
		AppName: "ci", Agent: a, AutoCreateSession: true,
		SessionService: session.InMemoryService(), ArtifactService: artifact.InMemoryService(),
		PluginConfig: runner.PluginConfig{Plugins: plugins},
	}
	r, err := runner.New(cfg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("log of %d characters, MaxChars %d\n", len(text), *clip)
	questions := []struct {
		text, want string
		stats      stats
	}{{text: *question, want: *want}, {text: *then, want: *wantThen}}
	for i := range *runs {
		fmt.Printf("run %d\n", i+1)
		counted.start = time.Now()
		for j := range questions {
			q := &questions[j]
			counted.sizes = nil
			answer, called, err := ask(ctx, r, fmt.Sprintf("session-%d", i), q.text)
			if err != nil {
				fmt.Printf("  error: %v\n", err)
			}
			q.stats.add(answer, q.want, called, counted.sizes, err)
		}
	}
	for i := range questions {
		fmt.Printf("question %d: %v\n", i+1, &questions[i].stats)
	}
}

// ask prints what happens, and returns the answer and the names of the tools
// that the model called.
func ask(ctx context.Context, r *runner.Runner, sessionID, question string) (answer string, tools []string, err error) {
	fmt.Printf("user: %s\n", question)
	for ev, err := range r.Run(ctx, "user", sessionID, genai.NewContentFromText(question, genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			return "", nil, err
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			switch {
			case p.FunctionCall != nil:
				tools = append(tools, p.FunctionCall.Name)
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
				answer = strings.TrimSpace(p.Text)
				fmt.Printf("agent: %s\n", answer)
			}
		}
	}
	return answer, tools, nil
}
