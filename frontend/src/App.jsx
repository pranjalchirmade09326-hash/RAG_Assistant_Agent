import { useEffect, useRef, useState } from 'react';

export default function App() {
  const [sessions, setSessions] = useState([]);
  const [sessionId, setSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [tickets, setTickets] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState('');
  const chatEndRef = useRef(null);

  const parseJsonSafe = async (res) => {
    const text = await res.text();
    if (!text) return {};
    try {
      return JSON.parse(text);
    } catch {
      return { detail: text };
    }
  };

  const fetchSessions = async () => {
    try {
      const res = await fetch('/api/sessions');
      if (!res.ok) return;
      const data = await parseJsonSafe(res);
      setSessions(data.sessions || []);
    } catch {
      // ignore initial load errors if backend is still starting
    }
  };

  const fetchTickets = async () => {
    try {
      const res = await fetch('/api/tickets');
      if (!res.ok) return;
      const data = await parseJsonSafe(res);
      setTickets(data.tickets || []);
    } catch {
      // ignore initial load errors if backend is still starting
    }
  };

  const loadSession = async (id) => {
    setSessionId(id);
    const res = await fetch(`/api/sessions/${id}/messages`);
    const data = await parseJsonSafe(res);
    setMessages(data.messages || []);
  };

  useEffect(() => {
    fetchSessions();
    fetchTickets();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const startNewChat = () => {
    setSessionId(null);
    setMessages([]);
  };

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadStatus(`Indexing ${file.name}...`);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/upload', { method: 'POST', body: formData });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || `Upload failed (HTTP ${res.status}). Is the backend running?`);
      setUploadStatus(`✓ ${data.message}`);
    } catch (err) {
      setUploadStatus(`✕ ${err.message}`);
    }
    e.target.value = '';
  };

  const sendMessage = async (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    setInput('');
    setMessages((prev) => [...prev, { role: 'user', content: trimmed }]);
    setLoading(true);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: trimmed, session_id: sessionId }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || `Request failed (HTTP ${res.status}). Is the backend running?`);

      setSessionId(data.session_id);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
          drafted_tickets: data.drafted_tickets || [],
        },
      ]);

      fetchSessions();
      if (data.drafted_tickets?.length) fetchTickets();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: `Error: ${err.message}` },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <h2>RAG Workflow Agent</h2>
        <button className="btn-primary" onClick={startNewChat}>+ New Chat</button>

        <div className="upload-box">
          <label className="upload-label">
            Upload Doc (.pdf / .txt / .md)
            <input type="file" accept=".pdf,.txt,.md" onChange={handleUpload} hidden />
          </label>
          {uploadStatus && <p className="upload-status">{uploadStatus}</p>}
        </div>

        <div className="session-list">
          <h4>Sessions</h4>
          {sessions.length === 0 && <p className="muted">No conversations yet.</p>}
          {sessions.map((s) => (
            <button
              key={s.id}
              className={`session-item ${s.id === sessionId ? 'active' : ''}`}
              onClick={() => loadSession(s.id)}
            >
              {s.title}
            </button>
          ))}
        </div>
      </aside>

      <main className="chat-panel">
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty-state">
              <h3>Ask your documents or draft workflow tickets</h3>
              <p>Upload a PDF/TXT on the left, then ask questions or say:</p>
              <code>"Draft a High priority ticket for login timeout issue"</code>
            </div>
          )}

          {messages.map((m, idx) => (
            <div key={idx} className={`msg ${m.role}`}>
              <div className="msg-role">{m.role === 'user' ? 'You' : 'Agent'}</div>
              <div className="msg-content">{m.content}</div>
              {m.sources && m.sources.length > 0 && (
                <div className="sources">
                  Sources: {m.sources.join(', ')}
                </div>
              )}
            </div>
          ))}

          {loading && <div className="msg assistant thinking">Thinking & calling tools...</div>}
          <div ref={chatEndRef} />
        </div>

        <form className="chat-input" onSubmit={sendMessage}>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question from your docs or draft a ticket..."
          />
          <button type="submit" disabled={loading}>Send</button>
        </form>
      </main>

      <aside className="tickets-panel">
        <h4>Drafted Tickets ({tickets.length})</h4>
        {tickets.length === 0 && <p className="muted">No tickets drafted yet.</p>}
        {tickets.map((t) => (
          <div key={t.id} className="ticket-card">
            <div className="ticket-header">
              <span className="ticket-id">{t.id}</span>
              <span className={`badge ${t.priority.toLowerCase()}`}>{t.priority}</span>
            </div>
            <strong>{t.title}</strong>
            <p>{t.description}</p>
            <small>{t.category} • {t.status}</small>
          </div>
        ))}
      </aside>
    </div>
  );
}
