"""mutclip.py <adk-go dir> <work dir> [name filter]: applies one change at a time through -overlay and lists the tests that notice."""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
repo, work = sys.argv[1], sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else ""
pkg = repo + "/exp/tooloutputclipping"
src = pkg + "/tooloutputclipping.go"
code = open(src, encoding="utf-8", newline="").read()
M = [
 # New
 ("MaxChars default 20,001", "cmp.Or(cfg.MaxChars, 20_000)", "cmp.Or(cfg.MaxChars, 20_001)"),
 ("MaxChars default 19,999", "cmp.Or(cfg.MaxChars, 20_000)", "cmp.Or(cfg.MaxChars, 19_999)"),
 ("Strategy default Head", "cmp.Or(cfg.Strategy, StrategyHeadTail)", "cmp.Or(cfg.Strategy, StrategyHead)"),
 ("HeadRatio default 0.6", "cmp.Or(cfg.HeadRatio, 0.5)", "cmp.Or(cfg.HeadRatio, 0.6)"),
 ("MaxArtifactBytes default 20 MiB + 1", "cmp.Or(cfg.MaxArtifactBytes, 20<<20)", "cmp.Or(cfg.MaxArtifactBytes, 20<<20+1)"),
 ("MaxArtifactBytes default 20 MiB - 1", "cmp.Or(cfg.MaxArtifactBytes, 20<<20)", "cmp.Or(cfg.MaxArtifactBytes, 20<<20-1)"),
 ("no check for negative MaxChars", "if cfg.MaxChars < 0 {", "if false {"),
 ("no check for unknown Strategy", "if !slices.Contains([]Strategy{StrategyHeadTail, StrategyHead, StrategyTail}, cfg.Strategy) {", "if false {"),
 ("HeadRatio may be negative", "cfg.HeadRatio <= 0 || ", ""),
 ("HeadRatio may be 1", "cfg.HeadRatio >= 1", "cfg.HeadRatio > 1"),
 ("HeadRatio may be NaN", " || math.IsNaN(cfg.HeadRatio)", " || (false && math.IsNaN(cfg.HeadRatio))"),
 ("no logger by default", "if cfg.Logger == nil {", "if false {"),
 ("ToolNames not copied", "cfg.ToolNames = slices.Clone(cfg.ToolNames)", ""),
 ("ExcludedToolNames not copied", "cfg.ExcludedToolNames = slices.Clone(cfg.ExcludedToolNames)", ""),
 ("DefaultName unused", "cmp.Or(cfg.Name, DefaultName)", "cfg.Name"),
 ("Name ignored", "cmp.Or(cfg.Name, DefaultName)", "DefaultName"),
 # afterTool
 ("ExcludedToolNames ignored", "slices.Contains(c.ExcludedToolNames, t.Name()) || ", ""),
 ("empty ToolNames means none", "len(c.ToolNames) > 0 && ", ""),
 ("ExcludedToolNames ignored for errors", "slices.Contains(c.ExcludedToolNames, t.Name()) || ", "err == nil && slices.Contains(c.ExcludedToolNames, t.Name()) || "),
 ("ToolNames ignored for errors", " || len(c.ToolNames) > 0 && !slices", " || err == nil && len(c.ToolNames) > 0 && !slices"),
 ("ToolNames ignored after the first", "!slices.Contains(c.ToolNames, t.Name())", "c.ToolNames[0] != t.Name()"),
 ("ToolNames ignored", " || len(c.ToolNames) > 0 && !slices.Contains(c.ToolNames, t.Name())", ""),
 ("set_model_response clipped", 'if err == nil && (t.Name() == "set_model_response" || t.Name() == "load_artifacts") {', 'if err == nil && t.Name() == "load_artifacts" {'),
 ("load_artifacts clipped", 'if err == nil && (t.Name() == "set_model_response" || t.Name() == "load_artifacts") {', 'if err == nil && t.Name() == "set_model_response" {'),
 ("set_model_response errors left alone", 'if err == nil && (t.Name() == "set_model_response" || t.Name() == "load_artifacts") {', 'if t.Name() == "set_model_response" || err == nil && t.Name() == "load_artifacts" {'),
 ("load_artifacts errors left alone", 'if err == nil && (t.Name() == "set_model_response" || t.Name() == "load_artifacts") {', 'if t.Name() == "load_artifacts" || err == nil && t.Name() == "set_model_response" {'),
 ("errors left alone", '''		text, _ := toolinternal.ModelErrorText(t.Name(), err)
		result = map[string]any{"error": text}
''', '''		_ = toolinternal.ModelErrorText
		return nil, nil
'''),
 ("raw error text", "text, _ := toolinternal.ModelErrorText(t.Name(), err)", "text := err.Error(); _ = toolinternal.ModelErrorText"),
 ("JSON failure returned", "as it would without the plugin.\n		return nil, nil\n", "as it would without the plugin.\n		return nil, jsonErr\n"),
 ("JSON failure ignored", "	if jsonErr != nil {\n", "	if false && jsonErr != nil {\n"),
 ("limit measured in bytes", "utf8.RuneCountInString(full) <= c.MaxChars", "len(full) <= c.MaxChars"),
 ("exactly MaxChars is clipped", "utf8.RuneCountInString(full) <= c.MaxChars", "utf8.RuneCountInString(full) < c.MaxChars"),
 ("MaxChars + 1 is left alone", "utf8.RuneCountInString(full) <= c.MaxChars", "utf8.RuneCountInString(full) <= c.MaxChars+1"),
 ("no artifact also costs room", "	if reference != nil {\n", "	if true {\n"),
 ("artifact fields not counted", "limit -= jsonLen(reference) - 1", "limit -= 0"),
 ("artifact fields counted one short", "limit -= jsonLen(reference) - 1", "limit -= jsonLen(reference) - 2"),
 ("artifact fields counted one long", "limit -= jsonLen(reference) - 1", "limit -= jsonLen(reference)"),
 ("no preview", "; chars <= limit {", "; chars <= limit || true {"),
 ("preview when it fits exactly", "; chars <= limit {", "; chars < limit {"),
 ("preview only when longer than MaxChars, artifact not counted", "; chars <= limit {", "; chars <= c.MaxChars {"),
 ("undecodable result cut field by field", "	if decodeErr == nil {", "	if decodeErr == nil || true {"),
 # errors
 ("error gets the artifact fields", "ok && len(result) == 1 {", "ok && len(result) == 1 && false {"),
 ("error with other fields cut as a failed call", "ok && len(result) == 1 {", "ok {"),
 ("error with other fields, one of them, cut as a failed call", "ok && len(result) == 1 {", "ok && len(result) <= 2 {"),
 ("Go error becomes a result", "			return nil, errortype.With(&clippedError{text, err}, errortype.Attribute(err).Value.AsString())\n", "			_, _ = clippedError{text, err}, errortype.With\n"),
 ("Go error returned whole", "errortype.With(&clippedError{text, err}, ", "errortype.With(err, "),
 ("telemetry gets the type of the clipped error", "errortype.With(&clippedError{text, err}, errortype.Attribute(err).Value.AsString())", "error(&clippedError{text, err}); _ = errortype.With"),
 ("telemetry gets the Go type of the tool's error", "errortype.Attribute(err).Value.AsString())", "fmt.Sprintf(\"%T\", err))"),
 ("telemetry gets the type of the wrapper", "errortype.Attribute(err).Value.AsString())", "errortype.Attribute(&clippedError{text, err}).Value.AsString())"),
 ("error: Strategy and HeadRatio ignored", "return c.clipString(text, c.MaxChars", "return (&clipper{Strategy: StrategyHeadTail, HeadRatio: 0.5}).clipString(text, c.MaxChars"),
 ("error: artifact has only the text", "reference := c.saveArtifact(ctx, t.Name(), full)", 'if e, ok := result["error"].(string); ok && len(result) == 1 { full = e }; reference := c.saveArtifact(ctx, t.Name(), full)'),
 ("error result becomes the tool's own map", 'return map[string]any{"error": text}, nil', 'result["error"] = text; return result, nil'),
 ("Go error in a result lost", 'ok && jsonLen(e) == jsonLen(clipped["error"])', 'ok && false'),
 ("Go error in a result left whole when it is long", 'ok && jsonLen(e) == jsonLen(clipped["error"])', 'ok'),
 ("error result becomes a Go error", 'return map[string]any{"error": text}, nil', "return nil, errors.New(text)"),
 ("clipped error does not unwrap", "func (e *clippedError) Unwrap() error { return e.err }", "func (e *clippedError) Unwrap() error { return nil }"),
 ("clipped error keeps its text", "func (e *clippedError) Error() string { return e.text }", "func (e *clippedError) Error() string { return e.err.Error() }"),
 ("error: no hint", "jsonLen(hint)+len(`\"\"`)) + hint", "jsonLen(hint)+len(`\"\"`))"),
 ("error: hint on the same line", '		hint = "\\n" + hint\n', "		hint = hint + \"\"\n"),
 ("error: hint not counted", "-jsonLen(hint)+len(`\"\"`)) + hint", ") + hint"),
 ("error: hint counted one short", "jsonLen(hint)+len(`\"\"`)) + hint", "jsonLen(hint)+len(`\"\"`)+1) + hint"),
 ("error: hint counted one long", "jsonLen(hint)+len(`\"\"`)) + hint", "jsonLen(hint)+len(`\"\"`)-1) + hint"),
 ("error: field name not counted", "c.MaxChars-len(`{\"error\":}`)-", "c.MaxChars-"),
 ("artifact fields left out", "	maps.Copy(clipped, reference)\n", ""),
 # measure
 ("empty map measured one short", "m.chars = 2 + max(len(value)-1, 0) // the braces and the commas", "m.chars = 1 + len(value)"),
 ("empty list measured one short", "m.chars = 2 + max(len(value)-1, 0) // the brackets and the commas", "m.chars = 1 + len(value)"),
 ("map measured without colons", "jsonLen(k) + 1 + m.fields[k].chars", "jsonLen(k) + m.fields[k].chars"),
 ("map measured one long", "jsonLen(k) + 1 + m.fields[k].chars", "jsonLen(k) + 2 + m.fields[k].chars"),
 ("list measured without commas", "m.chars = 2 + max(len(value)-1, 0) // the brackets and the commas", "m.chars = 2"),
 ("field name measured in bytes", "m.chars += jsonLen(k) + 1", "m.chars += len(k) + 2 + 1"),
 ("field name measured without escapes", "m.chars += jsonLen(k) + 1", "m.chars += utf8.RuneCountInString(k) + 2 + 1"),
 # clip
 ("string says it uses all it was offered", "		return s, jsonLen(s)\n", "		return s, max(limit, jsonLen(s))\n"),
 ("value of exactly limit cut", "case m.chars <= limit:", "case m.chars < limit:"),
 ("strings not cut", "	case isString:\n", "	case isString && false:\n"),
 ("maps not cut", "	case len(m.fields) > 0:\n", "	case false:\n"),
 ("lists not cut", "	case len(m.items) > 0:\n", "	case false:\n"),
 ("empty map cut", "	case len(m.fields) > 0:\n", "	case m.fields != nil:\n"),
 ("empty list cut", "	case len(m.items) > 0:\n", "	case m.items != nil:\n"),
 # clipMap
 ("map: one more character", "left := limit - 1 - len(fields)", "left := limit - len(fields)"),
 ("map: one less character", "left := limit - 1 - len(fields)", "left := limit - 2 - len(fields)"),
 ("map: commas not counted", "left := limit - 1 - len(fields)", "left := limit - 2"),
 ("map: colons not counted", "left -= jsonLen(k) + 1", "left -= jsonLen(k)"),
 ("map: field name in bytes", "left -= jsonLen(k) + 1", "left -= len(k) + 2 + 1"),
 ("map: field name without escapes", "left -= jsonLen(k) + 1", "left -= utf8.RuneCountInString(k) + 2 + 1"),
 ("map: says it uses all it was offered", "return out, limit - left", "return out, max(limit, limit-left)"),
 ("map: not from the smallest", "cmp.Compare(fields[a].chars, fields[b].chars)", "cmp.Compare(fields[b].chars, fields[a].chars)"),
 ("map: ties in random order", ", strings.Compare(a, b))", ")"),
 ("map: ties backwards by name", "strings.Compare(a, b)", "strings.Compare(b, a)"),
 ("map: fixed shares", "left/(len(keys)-i)", "left/(len(keys)-0*i)"),
 ("map: used room not subtracted", "		left -= chars\n", "		_ = chars\n"),
 # clipList
 ("list: item limit for one is one long", "itemLimit := limit - 2 // the brackets", "itemLimit := limit - 1"),
 ("list: item limit for one is one short", "itemLimit := limit - 2 // the brackets", "itemLimit := limit - 3"),
 ("list: one item limited as many", "	if len(items) > 1 {\n", "	if true {\n"),
 ("list: two items limited as one", "	if len(items) > 1 {\n", "	if len(items) > 2 {\n"),
 ("list: comma between two items not counted", "itemLimit = (limit - 4 - jsonLen(marker(len(items)))) / 2", "itemLimit = (limit - 3 - jsonLen(marker(len(items)))) / 2"),
 ("list: no item as text", "if item.chars > itemLimit && itemLimit >= 100 {", "if false {"),
 ("list: item that just fits as text", "item.chars > itemLimit && itemLimit", "item.chars >= itemLimit && itemLimit"),
 ("list: item one too long left whole", "item.chars > itemLimit && itemLimit", "item.chars > itemLimit+1 && itemLimit"),
 ("list: every item as text", "if item.chars > itemLimit && itemLimit >= 100 {", "if itemLimit >= 100 {"),
 ("list: item as text only if there is no room for it at all", "item.chars > itemLimit && itemLimit", "item.chars > limit-3-jsonLen(marker(len(items))) && itemLimit"),
 ("list: item as text of 99 characters", "itemLimit >= 100 {", "itemLimit >= 99 {"),
 ("list: no item as text of 100 characters", "itemLimit >= 100 {", "itemLimit > 100 {"),
 ("list: item as text in any room", " && itemLimit >= 100 {", " {"),
 ("list: item as text without Strategy and HeadRatio", "text := c.clipString(full, itemLimit)", "text := (&clipper{Strategy: StrategyHeadTail, HeadRatio: 0.5}).clipString(full, itemLimit)"),
 ("list: item as text one longer", "text := c.clipString(full, itemLimit)", "text := c.clipString(full, itemLimit+1)"),
 ("list: item as text one shorter", "text := c.clipString(full, itemLimit)", "text := c.clipString(full, itemLimit-1)"),
 ("list: item as text measured one short", "item.value, item.chars = text, jsonLen(text)", "item.value, item.chars = text, jsonLen(text)-1"),
 ("list: item as text measured one long", "item.value, item.chars = text, jsonLen(text)", "item.value, item.chars = text, jsonLen(text)+1"),
 ("list: item cut before it becomes text", "encodeJSON(items[next].value)", "encodeJSON(item.value)"),
 ("list: says it uses all it was offered", "return append(head, tail...), chars", "return append(head, tail...), max(chars, limit)"),
 ("list: item limit without the digits of the marker", "jsonLen(marker(len(items)))) / 2", "jsonLen(marker(0))) / 2"),
 ("list: item without room not tried again as the last one", "		item, ok := cut[next]\n", "		item, ok := cut[next]\n		if ok {\n			return false\n		}\n"),
 ("list: item limit only for StrategyHeadTail", "	if len(items) > 1 {\n", "	if len(items) > 1 && c.Strategy == StrategyHeadTail {\n"),
 ("list: item limit half of limit for one end", "jsonLen(marker(len(items)))) / 2\n", "jsonLen(marker(len(items)))) / 2\n		if c.Strategy != StrategyHeadTail {\n			itemLimit = limit / 2\n		}\n"),
 ("list: item limit half of limit", "itemLimit = (limit - 4 - jsonLen(marker(len(items)))) / 2", "itemLimit = limit / 2"),
 ("list: item limit one long", "itemLimit = (limit - 4 - jsonLen(marker(len(items)))) / 2", "itemLimit = (limit - 2 - jsonLen(marker(len(items)))) / 2"),
 ("list: item limit one short", "itemLimit = (limit - 4 - jsonLen(marker(len(items)))) / 2", "itemLimit = (limit - 6 - jsonLen(marker(len(items)))) / 2"),
 ("list: items cut twice", "			cut[next] = item\n", ""),
 ("list: starts one long", "chars := 1           //", "chars := 2 //"),
 ("list: starts one short", "chars := 1           //", "chars := 0 //"),
 ("list: item comma not counted for fit", "size := chars + item.chars + 1", "size := chars + item.chars"),
 ("list: marker always counted", "clipped := len(items) - len(head) - len(tail) - 1; clipped > 0", "clipped := len(items) - len(head) - len(tail) - 1; clipped >= 0"),
 ("list: marker never counted", "			size += jsonLen(marker(clipped)) + 1\n", "			_ = clipped\n"),
 ("list: marker comma not counted", "			size += jsonLen(marker(clipped)) + 1\n", "			size += jsonLen(marker(clipped))\n"),
 ("list: exact fit refused", "		if size > limit {", "		if size >= limit {"),
 ("list: one over accepted", "		if size > limit {", "		if size > limit+1 {"),
 ("list: item comma not added", "		chars += item.chars + 1\n", "		chars += item.chars\n"),
 ("list: Tail keeps the head", "headOpen, tailOpen := c.Strategy != StrategyTail,", "headOpen, tailOpen := true,"),
 ("list: Head keeps the tail", "c.Strategy != StrategyTail, c.Strategy != StrategyHead", "c.Strategy != StrategyTail, true"),
 ("list: head stops with the tail", "(wantHead || !tailOpen)", "wantHead"),
 ("list: head without the ratio", "(wantHead || !tailOpen)", "(wantHead || true)"),
 ("list: divided as a string is", "float64(len(head))/float64(kept) < c.HeadRatio", "len(head) < int(float64(kept+1)*c.HeadRatio)"),
 ("list: divided in halves", "float64(kept) < c.HeadRatio", "float64(kept) < 0.5"),
 ("list: head gets one more at exactly HeadRatio", "float64(kept) < c.HeadRatio", "float64(kept) <= c.HeadRatio"),
 ("list: first item from the tail", "wantHead := kept == 0 || ", "wantHead := "),
 ("list: ends when the tail does not take an item", "			tailOpen = take(&tail, len(items)-1-len(tail))\n", "			if !take(&tail, len(items)-1-len(tail)) {\n				break\n			}\n"),
 ("list: ends when the head does not take an item", "			headOpen = take(&head, len(head))\n", "			if !take(&head, len(head)) {\n				break\n			}\n"),
 ("list: marker without a cut", "clipped := len(items) - len(head) - len(tail); clipped > 0", "clipped := len(items) - len(head) - len(tail); clipped >= 0"),
 ("list: no marker", "		head = append(head, marker(clipped))\n", ""),
 ("list: marker not in the count", "		chars += jsonLen(marker(clipped)) + 1\n", ""),
 ("list: tail reversed", "	slices.Reverse(tail)\n", ""),
 # clipString
 ("string: always the full marker", "if jsonLen(marker(0)) > limit {", "if false {"),
 ("string: short marker sooner", "if jsonLen(marker(0)) > limit {", "if jsonLen(marker(0)) >= limit {"),
 ("string: three characters cut", "		if total <= len(short) {\n			return s\n		}\n", ""),
 ("string: four characters kept", "if total <= len(short) {", "if total <= len(short)+1 {"),
 ("string: one character too many", "return jsonLen(cut(i+1)) > limit", "return jsonLen(cut(i)) > limit"),
 ("string: one character too few", "return jsonLen(cut(i+1)) > limit", "return jsonLen(cut(i+1)) >= limit"),
 ("string: marker counts wrong", "total-kept, total)", "kept, total)"),
 ("string: search stops early", "sort.Search(min(total, limit),", "sort.Search(min(total, limit)/2,"),
 # split
 ("split: StrategyHead ignored", "		head := kept\n", "		head := kept / 2\n"),
 ("split: StrategyTail ignored", "			head = 0\n", "			head = kept / 2\n"),
 ("split: head may be empty", "min(max(int(float64(kept)*c.HeadRatio), 1), kept)", "min(int(float64(kept)*c.HeadRatio), kept)"),
 ("split: one from the head when none is kept", "min(max(int(float64(kept)*c.HeadRatio), 1), kept)", "max(int(float64(kept)*c.HeadRatio), 1)"),
 ("split: HeadRatio ignored", "int(float64(kept)*c.HeadRatio)", "kept/2"),
 ("string: three characters or more cut", "if total <= len(short) {", "if total < len(short) {"),
 # preview
 ("preview: missing fields as null", "if !ok || jsonLen(v) > 256 {", "if _ = ok; jsonLen(v) > 256 {"),
 ("preview: field limit 255", "jsonLen(v) > 256 {", "jsonLen(v) > 255 {"),
 ("preview: field limit 257", "jsonLen(v) > 256 {", "jsonLen(v) > 257 {"),
 ("preview: no status", '[]string{"status", ', '[]string{'),
 ("preview: no error", '"error", "error_message"', '"error_message"'),
 ("preview: no error_message", '"error", "error_message"', '"error"'),
 ("preview: no isError", ', "isError", ', ', '),
 ("preview: field limit in bytes", "jsonLen(v) > 256 {", "len(fmt.Sprint(v))+2 > 256 {"),
 ("preview: stops at a long field that is there", "		if !ok || jsonLen(v) > 256 {\n			continue\n		}\n", "		if !ok {\n			continue\n		}\n		if jsonLen(v) > 256 {\n			break\n		}\n"),
 ("preview: stops at a long field", "jsonLen(v) > 256 {\n			continue", "jsonLen(v) > 256 {\n			break"),
 ("preview: stops at a field without room", "			delete(out, k)\n", "			delete(out, k)\n			break\n"),
 ("preview: isError before status", '"status", "error", "error_message", "isError", "is_error"}', '"isError", "status", "error", "error_message", "is_error"}'),
 ("preview: no is_error", ', "is_error"}', '}'),
 ("preview: of the decoded result if there is one", "	return c.preview(result, full, reference), nil\n", "	if decodeErr == nil {\n		return c.preview(decoded, full, reference), nil\n	}\n	return c.preview(result, full, reference), nil\n"),
 ("preview: Go error left out", "if !ok || jsonLen(v) > 256 {", "if _, isErr := v.(error); isErr || !ok || jsonLen(v) > 256 {"),
 ("preview: false left out", "if !ok || jsonLen(v) > 256 {", "if !ok || v == false || jsonLen(v) > 256 {"),
 ("preview: error before status", '"status", "error", "error_message"', '"error", "status", "error_message"'),
 ("preview: error_message before error", '"error", "error_message", "isError"', '"error_message", "error", "isError"'),
 ("preview: isError before error_message", '"error_message", "isError", "is_error"', '"isError", "error_message", "is_error"'),
 ("preview: is_error before isError", '"isError", "is_error"}', '"is_error", "isError"}'),
 ("preview: of the decoded result", "return c.preview(result, full, reference), nil", "return c.preview(decoded, full, reference), nil"),
 ("preview: Strategy and HeadRatio ignored", 'out["output"] = c.clipString(', 'out["output"] = (&clipper{Strategy: StrategyHeadTail, HeadRatio: 0.5}).clipString('),
 ("preview: original_chars in bytes", '"original_chars": utf8.RuneCountInString(full)', '"original_chars": len(full)'),
 ("preview: not marked as clipped", '"clipped": true, ', ''),
 ("preview: null dropped", "if !ok || jsonLen(v) > 256 {", "if v == nil || !ok || jsonLen(v) > 256 {"),
 ("preview: room for the output one long", "c.MaxChars-jsonLen(out)-len(outputField))", "c.MaxChars-jsonLen(out)-len(outputField)+1)"),
 ("preview: room for the output one short", "c.MaxChars-jsonLen(out)-len(outputField))", "c.MaxChars-jsonLen(out)-len(outputField)-1)"),
 ("preview: field kept without room", "			delete(out, k)\n", ""),
 ("preview: room one long", "len(outputField+`\"...\"`) > c.MaxChars", "len(outputField+`\"...\"`) > c.MaxChars+1"),
 ("preview: room one short", "len(outputField+`\"...\"`) > c.MaxChars", "len(outputField+`\"...\"`) >= c.MaxChars"),
 ("preview: note about the artifact not counted for the status fields", "len(outputField+`\"...\"`) > c.MaxChars", "len(outputField+`\"...\"`)-len(fmt.Sprint(reference[\"_clipped_hint\"]))+5 > c.MaxChars"),
 ("preview: no artifact fields", "	maps.Copy(out, reference)\n", ""),
 ("preview: output too long", "c.clipString(full, c.MaxChars-jsonLen(out)-len(outputField))", "c.clipString(full, c.MaxChars-jsonLen(out))"),
 # saveArtifact
 ("artifact saved unasked", "	if !c.SaveToArtifact {\n", "	if false {\n"),
 ("artifact saved unasked for a result within MaxChars", """	if utf8.RuneCountInString(full) <= c.MaxChars {
		return nil, nil
	}

	reference := c.saveArtifact(ctx, t.Name(), full)
""", """	reference := c.saveArtifact(ctx, t.Name(), full)
	if utf8.RuneCountInString(full) <= c.MaxChars {
		return nil, nil
	}
"""),
 ("artifact service gets another context", "artifacts.Save(ctx, name", "artifacts.Save(struct{ agent.Context }{ctx}, name"),
 ("logger gets another context", "c.Logger.WarnContext(ctx, ", "c.Logger.WarnContext(struct{ agent.Context }{ctx}, "),
 ("no check for the artifact service", "	case artifacts == nil:\n", "	case false:\n"),
 ("artifact of exactly MaxArtifactBytes refused", "len(full) > c.MaxArtifactBytes", "len(full) >= c.MaxArtifactBytes"),
 ("artifact size not checked", "case c.MaxArtifactBytes >= 0 && len(full) > c.MaxArtifactBytes:", "case false:"),
 ("artifact size in characters", "len(full) > c.MaxArtifactBytes", "utf8.RuneCountInString(full) > c.MaxArtifactBytes"),
 ("negative MaxArtifactBytes taken for the default", "cmp.Or(cfg.MaxArtifactBytes, 20<<20)", "cmp.Or(max(cfg.MaxArtifactBytes, 0), 20<<20)"),
 ("negative MaxArtifactBytes refuses all", "c.MaxArtifactBytes >= 0 && ", ""),
 ("artifact as a JSON blob", "genai.NewPartFromText(full)", 'genai.NewPartFromBytes([]byte(full), "application/json")'),
 ("artifact save error ignored", "saveErr != nil {", "saveErr != nil && false {"),
 ("artifact not saved", "if _, saveErr := artifacts.Save(ctx, name, genai.NewPartFromText(full)); saveErr != nil {", "if saveErr := error(nil); genai.NewPartFromText == nil {"),
 ("artifact service error logged in full", '			err = fmt.Errorf("artifact service error of type %T", saveErr)\n', "			err = saveErr\n"),
 ("type of the wrapping error logged", "			for errors.Unwrap(saveErr) != nil {\n", "			for false {\n"),
 ("no record of the failure", '''		c.Logger.WarnContext(ctx, "full tool output not saved as an artifact",
			"tool", toolName, "function_call_id", ctx.FunctionCallID(), "error", err)
''', ""),
 ("reference to an unsaved artifact", '''"function_call_id", ctx.FunctionCallID(), "error", err)
		return nil
''', '''"function_call_id", ctx.FunctionCallID(), "error", err)
'''),
 ("only one wrapper removed from the logged type", "			for errors.Unwrap(saveErr) != nil {\n", "			if errors.Unwrap(saveErr) != nil {\n"),
 ("text of the innermost error logged", 'artifact service error of type %T"', 'artifact service error of type %[1]T: %[1]v"'),
 ("no call ID in the record", '"function_call_id", ctx.FunctionCallID(), ', ""),
 ("no tool in the record", '"tool", toolName, ', ""),
 ("artifact of the decoded result", "reference := c.saveArtifact(ctx, t.Name(), full)", "zz, _ := converters.ToMapStructure(result); zzFull, _ := encodeJSON(zz); reference := c.saveArtifact(ctx, t.Name(), zzFull)"),
 ("no hint", '		"_clipped_hint":     fmt.Sprintf(', '		"_clipped_hint2":    fmt.Sprintf('),
 # names and JSON
 ("name: capitals replaced", "[^A-Za-z0-9_.-]+", "[^a-z0-9_.-]+"),
 ("name: dots replaced", "[^A-Za-z0-9_.-]+", "[^A-Za-z0-9_-]+"),
 ("name: hyphens replaced", "[^A-Za-z0-9_.-]+", "[^A-Za-z0-9_.]+"),
 ("name: every unsafe character replaced on its own", "[^A-Za-z0-9_.-]+", "[^A-Za-z0-9_.-]"),
 ("name: start not trimmed", 'strings.Trim(unsafeInFileName', 'strings.TrimRight(unsafeInFileName'),
 ("name: end not trimmed", 'strings.Trim(unsafeInFileName', 'strings.TrimLeft(unsafeInFileName'),
 ("name: hash of the safe name", "sha256.Sum256([]byte(s))", "sha256.Sum256([]byte(safe))"),
 ("name: tool part one shorter", "fileNamePart(toolName, 64)", "fileNamePart(toolName, 63)"),
 ("name: call part one shorter", "fileNamePart(ctx.FunctionCallID(), 48)", "fileNamePart(ctx.FunctionCallID(), 47)"),
 ("name: unsafe characters kept", 'unsafeInFileName.ReplaceAllString(s, "_")', "s"),
 ("name: not trimmed", 'strings.Trim(unsafeInFileName.ReplaceAllString(s, "_"), "_")', 'unsafeInFileName.ReplaceAllString(s, "_")'),
 ("name: longest is hashed", "if len(safe) > maxLen {", "if len(safe) >= maxLen {"),
 ("name: cut without a hash", "safe = safe[:maxLen-len(hash)] + hash", "safe = safe[:maxLen]; _ = hash"),
 ("name: may be empty", 'cmp.Or(safe, "tool")', "safe"),
 ("JSON: <, > and & escaped", "	enc.SetEscapeHTML(false)\n", ""),
 ("JSON: trailing newline", 'strings.TrimSuffix(b.String(), "\\n")', "b.String()"),
]
names = set(open(only, encoding="utf-8").read().splitlines()) if os.path.isfile(only) else None
M = [m for m in M if (m[0] in names if names is not None else only in m[0])]
def run(i):
    name, old, new = M[i]
    if code.count(old) != 1:
        return name, "BAD MUTANT: %d matches" % code.count(old)
    d = f"{work}/m{i}"; os.makedirs(d, exist_ok=True)
    open(d + "/a.go", "w", encoding="utf-8", newline="").write(code.replace(old, new))
    json.dump({"Replace": {src: d + "/a.go"}}, open(d + "/o.json", "w"))
    try:
        r = subprocess.run(["go", "test", "-overlay", d + "/o.json", "-vet=off", "-count=1", "-timeout", "20s", "./exp/tooloutputclipping/"],
                           cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    except subprocess.TimeoutExpired:
        return name, "TIMEOUT"
    out = r.stdout + r.stderr
    if r.returncode == 0:
        return name, "SURVIVED"
    if "[build failed]" in out or "[setup failed]" in out:
        return name, "BUILD FAILED: " + " ".join(out.split())[:200]
    fails = re.findall(r"^\s*--- FAIL: (\S+)", out, re.M)
    leaf = [f for f in fails if not any(o.startswith(f + "/") for o in fails)]
    if "test timed out" in out:
        leaf.append("(timed out)")
    if re.search(r"^panic: (?!test timed out)", out, re.M):
        leaf.append("(panic)")
    return name, "killed by " + ", ".join(leaf[:4]) + (f" and {len(leaf)-4} more" if len(leaf) > 4 else "")
with ThreadPoolExecutor(int(os.environ.get("MUT_WORKERS", "3"))) as ex:
    res = list(ex.map(run, range(len(M))))
for n, r in res:
    print(f"{'  ' if r.startswith('killed') else '!!'} {n}: {r}")
print(len(res), "mutants,", sum(r.startswith("killed") for _, r in res), "killed")
if any(r.startswith(("BAD MUTANT", "BUILD FAILED")) for _, r in res):
    sys.exit("some mutants tested nothing")
