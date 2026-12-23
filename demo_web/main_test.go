package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func get(s *server, method, host, path string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, "http://"+host+path, nil)
	w := httptest.NewRecorder()
	s.ServeHTTP(w, r)
	return w
}

func TestServer(t *testing.T) {
	s, err := newServer([]string{"demo.test"})
	if err != nil {
		t.Fatal(err)
	}
	a := "/models/A-" + modelList[:16] + ".bin"
	for _, c := range []struct {
		method, host, path string
		want               int
	}{
		{"GET", "demo.test", "/", 200}, {"HEAD", "demo.test", "/app.js", 200}, {"GET", "demo.test", "/worker.js", 200},
		{"GET", "10.0.0.1:8080", "/healthz", 200}, {"GET", "evil.test", "/", 421}, {"POST", "demo.test", "/", 405},
		{"GET", "demo.test", "/main.go", 404}, {"GET", "demo.test", "/../models.sha256", 404}, {"GET", "demo.test", a, 503},
	} {
		if got := get(s, c.method, c.host, c.path).Code; got != c.want {
			t.Errorf("%s %s%s: %d, want %d", c.method, c.host, c.path, got, c.want)
		}
	}
	if p := get(s, "GET", "demo.test", "/").Header().Get("Content-Security-Policy"); strings.Contains(p, "unsafe") {
		t.Errorf("page policy: %s", p)
	}
}

func TestWrongModelIsRefused(t *testing.T) {
	s, _ := newServer([]string{"demo.test"})
	folder := t.TempDir()
	if s.loadModels(folder) == nil {
		t.Error("an empty folder was accepted")
	}
	for _, n := range []string{"A.onnx", "B.onnx"} {
		os.WriteFile(filepath.Join(folder, n), []byte("something else"), 0o600)
	}
	if err := s.loadModels(folder); err == nil || !strings.Contains(err.Error(), "not the expected file") {
		t.Errorf("got %v", err)
	}
	if got := get(s, http.MethodGet, "demo.test", "/models/A-"+modelList[:16]+".bin").Code; got != 503 {
		t.Errorf("got %d", got)
	}
}
