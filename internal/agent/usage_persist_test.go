package agent

import (
	"encoding/json"
	"path/filepath"
	"testing"

	"reasonix/internal/provider"
)

// TestUsagePersistsThroughSessionSave pins the durable token-usage metadata:
// provider-reported usage attached to an assistant message must survive both
// the .jsonl checkpoint and the .events.jsonl event log, so external usage
// trackers (e.g. Token Monitor) can read real spend back from session files.
func TestUsagePersistsThroughSessionSave(t *testing.T) {
	path := filepath.Join(t.TempDir(), "session.jsonl")
	usage := &provider.Usage{
		PromptTokens:     1234,
		CompletionTokens: 567,
		TotalTokens:      1801,
		CacheHitTokens:   800,
		CacheMissTokens:  434,
		ReasoningTokens:  200,
		FinishReason:     "tool_calls",
	}
	s := NewSession("system")
	s.Add(provider.Message{Role: provider.RoleUser, Content: "prompt"})
	s.Add(provider.Message{Role: provider.RoleAssistant, Content: "reply", Usage: usage})

	if err := s.SaveSnapshot(path); err != nil {
		t.Fatalf("SaveSnapshot: %v", err)
	}

	// 1. Round-trip through the .jsonl checkpoint.
	loaded, err := LoadSession(path)
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	msgs := loaded.Snapshot()
	if len(msgs) != 3 {
		t.Fatalf("loaded %d messages, want 3 (system + user + assistant)", len(msgs))
	}
	got := msgs[2].Usage
	if got == nil {
		t.Fatalf("loaded assistant message lost usage: %+v", msgs[1])
	}
	if *got != *usage {
		t.Errorf("loaded usage = %+v, want %+v", *got, *usage)
	}
	if msgs[1].Usage != nil {
		t.Errorf("user message unexpectedly carries usage: %+v", msgs[1].Usage)
	}

	// 2. The event log carries the same usage on the append record.
	records := readSessionEventsForTest(t, path)
	if len(records) == 0 {
		t.Fatalf("no event records written")
	}
	last := records[len(records)-1]
	var found *provider.Usage
	for _, m := range last.Messages {
		if m.Role == provider.RoleAssistant && m.Usage != nil {
			found = m.Usage
			break
		}
	}
	if found == nil {
		t.Fatalf("event log record has no assistant message with usage: %+v", last.Messages)
	}
	if *found != *usage {
		t.Errorf("event log usage = %+v, want %+v", *found, *usage)
	}
}

// TestUsageOmitsWhenAbsent keeps the wire JSON stable for messages written by
// older builds: an assistant message without usage must not emit a "usage" key,
// so a session re-saved by a newer build stays byte-compatible with its
// history (digest/prefix bookkeeping compares serialized bytes).
func TestUsageOmitsWhenAbsent(t *testing.T) {
	s := NewSession("system")
	s.Add(provider.Message{Role: provider.RoleAssistant, Content: "plain", WorkDurationMs: 5})

	raw, err := json.Marshal(s.Snapshot()[0])
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if json.Valid(raw) == false {
		t.Fatalf("invalid json: %s", raw)
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if _, ok := obj["usage"]; ok {
		t.Errorf("assistant message without usage emitted a usage key: %s", raw)
	}
}
