package handler

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/seifghazi/claude-code-monitor/internal/config"
	"github.com/seifghazi/claude-code-monitor/internal/middleware"
	"github.com/seifghazi/claude-code-monitor/internal/model"
	"github.com/seifghazi/claude-code-monitor/internal/service"
)

// fakeStorage records the last request passed to the storage service.
type fakeStorage struct {
	saved   *model.RequestLog
	updated *model.RequestLog
}

func (f *fakeStorage) SaveRequest(r *model.RequestLog) (string, error) {
	f.saved = r
	return r.RequestID, nil
}
func (f *fakeStorage) GetRequests(int, int) ([]model.RequestLog, int, error) { return nil, 0, nil }
func (f *fakeStorage) ClearRequests() (int, error)                           { return 0, nil }
func (f *fakeStorage) UpdateRequestWithGrading(string, *model.PromptGrade) error {
	return nil
}
func (f *fakeStorage) UpdateRequestWithResponse(r *model.RequestLog) error {
	f.updated = r
	return nil
}
func (f *fakeStorage) EnsureDirectoryExists() error { return nil }
func (f *fakeStorage) GetRequestByShortID(string) (*model.RequestLog, string, error) {
	return nil, "", nil
}
func (f *fakeStorage) GetConfig() *config.StorageConfig                   { return nil }
func (f *fakeStorage) GetAllRequests(string) ([]*model.RequestLog, error) { return nil, nil }

// flushRecorder counts flushes.
type flushRecorder struct {
	*httptest.ResponseRecorder
	flushes int
}

func (f *flushRecorder) Flush() { f.flushes++; f.ResponseRecorder.Flush() }

func streamResp(body string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestStreamingPreservesSSEFraming(t *testing.T) {
	upstream := "event: message_start\n" +
		`data: {"type":"message_start","message":{"id":"msg_1","model":"m","stop_reason":null}}` + "\n\n" +
		": keepalive comment\n\n" +
		"event: content_block_delta\n" +
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}` + "\n\n" +
		"event: message_delta\n" +
		`data: {"type":"message_delta","usage":{"output_tokens":7}}` + "\n\n" +
		"event: message_stop\n" +
		`data: {"type":"message_stop"}` + "\n\n"

	store := &fakeStorage{}
	h := &Handler{storageService: store}
	rec := &flushRecorder{ResponseRecorder: httptest.NewRecorder()}
	middleware.Logging(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h.handleStreamingResponse(w, streamResp(upstream), &model.RequestLog{}, time.Now())
	})).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", nil))

	if got := rec.Body.String(); got != upstream {
		t.Fatalf("stream not byte-identical:\n got %q\nwant %q", got, upstream)
	}
	if rec.flushes < strings.Count(upstream, "\n") {
		t.Fatalf("expected a flush per line, got %d", rec.flushes)
	}

	// Existing response logging still works.
	resp := store.updated.Response
	if len(resp.StreamingChunks) != 4 {
		t.Fatalf("want 4 data chunks logged, got %d", len(resp.StreamingChunks))
	}
	var body map[string]interface{}
	if err := json.Unmarshal(resp.Body, &body); err != nil {
		t.Fatal(err)
	}
	if body["id"] != "msg_1" {
		t.Fatalf("message id not captured: %v", body)
	}
	if !strings.Contains(string(resp.Body), `"text":"hi"`) || !strings.Contains(string(resp.Body), `"output_tokens":7`) {
		t.Fatalf("text/usage not captured: %s", resp.Body)
	}
}

func TestStreamingLargeChunkAndUnterminatedTail(t *testing.T) {
	big := strings.Repeat("x", 1<<20) // 1 MiB, far over bufio.Scanner's 64 KiB limit
	line1 := `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + big + `"}}`
	upstream := line1 + "\n\n" + `data: {"type":"message_stop"}` // no trailing newline

	store := &fakeStorage{}
	h := &Handler{storageService: store}
	rec := &flushRecorder{ResponseRecorder: httptest.NewRecorder()}
	h.handleStreamingResponse(rec, streamResp(upstream), &model.RequestLog{}, time.Now())

	if rec.Body.String() != upstream {
		t.Fatalf("large stream altered: got %d bytes want %d", rec.Body.Len(), len(upstream))
	}
	chunks := store.updated.Response.StreamingChunks
	if len(chunks) != 2 || chunks[0] != line1 {
		t.Fatalf("chunks not logged intact: %d", len(chunks))
	}
	if !strings.Contains(string(store.updated.Response.Body), big) {
		t.Fatal("large text not captured in response body")
	}
}

func TestStoredRequestBodyKeepsExtraFieldsAndRedacts(t *testing.T) {
	raw := []byte(`{"model":"claude-x","max_tokens":10,"stream":true,
		"context_management":{"edits":[{"type":"clear"}]},
		"output_config":{"effort":"high"},
		"metadata":{"user_id":"u1","api_key":"sk-SECRET1"},
		"messages":[{"role":"user","content":"hi"}],
		"x-api-key":"sk-SECRET2","Authorization":"Bearer SECRET3",
		"nested":[{"access_token":"SECRET4","client_secret":"SECRET5","password":"SECRET6"}],
		"big":12345678901234567890}`)
	var parsed model.AnthropicRequest
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(storedRequestBody(raw, parsed))
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	for _, want := range []string{`"context_management"`, `"output_config"`, `"effort":"high"`, `"user_id":"u1"`, `"max_tokens":10`, `12345678901234567890`} {
		if !strings.Contains(s, want) {
			t.Errorf("missing %s in %s", want, s)
		}
	}
	for _, secret := range []string{"SECRET1", "SECRET2", "SECRET3", "SECRET4", "SECRET5", "SECRET6"} {
		if strings.Contains(s, secret) {
			t.Errorf("secret %s leaked: %s", secret, s)
		}
	}
}

func TestStoredRequestBodyFallsBack(t *testing.T) {
	parsed := model.AnthropicRequest{Model: "m"}
	if got := storedRequestBody([]byte("not json"), parsed); got.(model.AnthropicRequest).Model != "m" {
		t.Fatalf("fallback failed: %v", got)
	}
}

func TestStoredRequestBodySQLiteRoundTrip(t *testing.T) {
	store, err := service.NewSQLiteStorageService(&config.StorageConfig{DBPath: filepath.Join(t.TempDir(), "t.db")})
	if err != nil {
		t.Fatal(err)
	}
	raw := []byte(`{"model":"m","messages":[],"output_config":{"effort":"low"},"api_key":"sk-SECRET"}`)
	var parsed model.AnthropicRequest
	_ = json.Unmarshal(raw, &parsed)
	log := &model.RequestLog{RequestID: "req_test_1", Timestamp: time.Now().Format(time.RFC3339),
		Method: "POST", Endpoint: "/v1/messages", Body: storedRequestBody(raw, parsed), Model: "m"}
	if _, err := store.SaveRequest(log); err != nil {
		t.Fatal(err)
	}
	all, err := store.GetAllRequests("all")
	if err != nil || len(all) != 1 {
		t.Fatalf("read back failed: %v %d", err, len(all))
	}
	out, _ := json.Marshal(all[0].Body)
	if !strings.Contains(string(out), `"output_config":{"effort":"low"}`) || strings.Contains(string(out), "SECRET") {
		t.Fatalf("stored body wrong: %s", out)
	}
}

func TestWithModelKeepsUnmodelledFields(t *testing.T) {
	raw := []byte(`{"model":"a","output_config":{"effort":"medium"},"context_management":{"edits":[]},"max_tokens":12345678901234567890}`)
	out, err := withModel(raw, "b")
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]json.RawMessage
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if string(got["model"]) != `"b"` || string(got["output_config"]) != `{"effort":"medium"}` ||
		string(got["context_management"]) != `{"edits":[]}` || string(got["max_tokens"]) != `12345678901234567890` {
		t.Fatalf("unexpected body: %s", out)
	}
	if _, err := withModel([]byte("not json"), "b"); err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}
