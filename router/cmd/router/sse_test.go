package main

import (
	"io"
	"strings"
	"testing"
	"testing/iotest"
)

func TestStreamCompletion(t *testing.T) {
	for _, tc := range []struct {
		payload string
		done    bool
	}{
		{"data: {\"text\":\"data: [DONE]\"}\n\n", false},
		{"data: [DONE]more\n\n", false},
		{"data: [DON", false},
		{"data: " + strings.Repeat("x", 1024) + "data: [DONE]\n\n", false},
		{"data: " + strings.Repeat("x", 1024) + "\n\ndata: [DONE]\r\n\r\n", true},
		{"data:[DONE]\n\n", true},
	} {
		src := iotest.OneByteReader(strings.NewReader(tc.payload))
		s := eventStream{ReadCloser: io.NopCloser(src)}
		got, err := io.ReadAll(&s)
		if err != nil || string(got) != tc.payload || s.done != tc.done {
			t.Fatalf("streaming forwarding failed, done=%v want %v, err=%v", s.done, tc.done, err)
		}
	}
}
