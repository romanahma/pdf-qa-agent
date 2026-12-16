import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import './App.css'

const API = '/api'

function cleanMarkdown(text = '') {
  const textarea = document.createElement('textarea')
  let decoded = String(text)

  for (let i = 0; i < 3; i++) {
    textarea.innerHTML = decoded

    if (textarea.value === decoded) break

    decoded = textarea.value
  }

  return decoded
    .replace(/\\([*_#`])/g, '$1')
    .replace(/\\t/g, '  ')
    .replace(/\uF0B7/g, '•')
    .replace(//g, '•')
    .replace(/P/gi, 'P')
}

function App() {
  const [documents, setDocuments] = useState([])
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState([])
  const [selectedFile, setSelectedFile] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [asking, setAsking] = useState(false)
  const [loadingDocs, setLoadingDocs] = useState(true)
  const [error, setError] = useState('')
  const fileInput = useRef(null)
  const chatEnd = useRef(null)

  const loadDocuments = async () => {
    try {
      const response = await fetch(`${API}/documents`)
      if (!response.ok) throw new Error('Could not load documents.')
      const data = await response.json()
      setDocuments(data.documents || [])
    } catch (err) {
      setError(`${err.message} Make sure the FastAPI backend is running on port 8001.`)
    } finally {
      setLoadingDocs(false)
    }
  }

  useEffect(() => {
    loadDocuments()
  }, [])

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, asking])

  const handleUpload = async (event) => {
    event.preventDefault()
    if (!selectedFile) {
      setError('Please select a PDF file first.')
      return
    }

    if (!selectedFile.name.toLowerCase().endsWith('.pdf')) {
      setError('Only PDF files are supported.')
      return
    }

    setUploading(true)
    setError('')

    const formData = new FormData()
    formData.append('file', selectedFile)

    try {
      const response = await fetch(`${API}/upload`, {
        method: 'POST',
        body: formData,
      })
      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'PDF upload failed.')
      }

      setSelectedFile(null)
      if (fileInput.current) fileInput.current.value = ''
      await loadDocuments()

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          content: `Successfully uploaded and indexed "${data.filename}". ${data.total_pages} pages processed and ${data.total_chunks} chunks added to the knowledge base.`,
          sources: [],
        },
      ])
    } catch (err) {
      setError(err.message)
    } finally {
      setUploading(false)
    }
  }

  const handleAsk = async (event) => {
    event.preventDefault()
    const currentQuestion = question.trim()

    if (!currentQuestion || asking) return

    setError('')
    setQuestion('')
    setMessages((previous) => [
      ...previous,
      { role: 'user', content: currentQuestion },
    ])
    setAsking(true)

    try {
      const response = await fetch(`${API}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: currentQuestion }),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Could not get an answer.')
      }

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
        },
      ])
    } catch (err) {
      setError(err.message)
      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          content: 'Sorry, I could not process your question. Please check the backend and try again.',
          sources: [],
        },
      ])
    } finally {
      setAsking(false)
    }
  }

  const formatSource = (source, index) => {
    const rawTitle = source.document_title || source.filename || 'Document'
    const title = cleanMarkdown(
      rawTitle.replace(/^[a-f0-9]{32}_/i, '')
    )

    const page = cleanMarkdown(
      source.page_number
        ? `Page ${source.page_number}`
        : 'Page not specified'
    )

    const section = source.section
      ? cleanMarkdown(source.section)
      : ''

    return (
      <details className="source-card" key={`${source.source_id || 'source'}-${index}`}>
        <summary className="source-summary">
          <div className="source-icon">PDF</div>
          <div className="source-info">
            <strong>{title}</strong>
            <span>{page}{section ? ` · ${section}` : ''}</span>
          </div>
          {source.source_id && (
            <span className="source-id">{source.source_id}</span>
          )}
          <span className="source-chevron">⌄</span>
        </summary>

        <div className="source-excerpt">
          {source.heading_path && (
            <strong>{cleanMarkdown(source.heading_path)}</strong>
          )}
          <p>
            {cleanMarkdown(source.content || 'Source text is unavailable.')}
          </p>
        </div>
      </details>
    )
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">P</div>
          <div>
            <h1>DocuMind</h1>
            <span>AI Knowledge Assistant</span>
          </div>
        </div>

        <div className="sidebar-section">
          <div className="section-heading">
            <span>Your documents</span>
            <span className="count">{documents.length}</span>
          </div>

          <form className="upload-box" onSubmit={handleUpload}>
            <input
              ref={fileInput}
              type="file"
              accept=".pdf,application/pdf"
              onChange={(event) => setSelectedFile(event.target.files?.[0] || null)}
              hidden
            />

            <button
              type="button"
              className="file-picker"
              onClick={() => fileInput.current?.click()}
              disabled={uploading}
            >
              <span className="upload-symbol">↑</span>
              <strong>{selectedFile ? 'Change PDF' : 'Choose a PDF'}</strong>
              <small>PDF files · Maximum 25 MB</small>
            </button>

            {selectedFile && (
              <div className="selected-file">
                <span>📄 {selectedFile.name}</span>
              </div>
            )}

            <button className="upload-button" type="submit" disabled={uploading || !selectedFile}>
              {uploading ? 'Uploading and indexing...' : 'Upload document'}
            </button>
          </form>

          <div className="document-list">
            {loadingDocs ? (
              <p className="muted">Loading documents...</p>
            ) : documents.length === 0 ? (
              <p className="muted">No documents found. Upload a PDF to get started.</p>
            ) : (
              documents.map((doc, index) => (
                <div className="document-item" key={`${doc.filename}-${index}`}>
                  <div className="pdf-icon">PDF</div>
                  <div className="document-info">
                    <strong title={doc.document_title || doc.filename}>
                    {(doc.document_title || doc.filename || 'Untitled PDF')
                   .replace(/^[a-f0-9]{32}_/i, '')}
                    </strong>
                    <span>{doc.chunks} indexed chunks</span>
                  </div>
                  <span className="status-dot" title="Indexed"></span>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="sidebar-footer">
          <span className="online-dot"></span>
          RAG system connected through API
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div>
            <div className="eyebrow">YOUR DOCUMENT WORKSPACE</div>
            <h2>Chat with your documents</h2>
          </div>
          <div className="system-status">
            <span className="online-dot"></span>
            Local workspace
          </div>
        </header>

        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">✦</div>
              <p className="eyebrow">WELCOME TO DOCUMIND</p>
              <h3>Ask your documents<br />anything.</h3>
              <p className="welcome-description">
                Your AI assistant searches your uploaded PDFs and answers
                using relevant document evidence and source references.
              </p>

              <div className="suggestion-grid">
                <button onClick={() => setQuestion('Summarize the main topics in my documents.')}>
                  <span>✧</span>
                  Summarize my documents
                </button>
                <button onClick={() => setQuestion('What are the key policies mentioned in my documents?')}>
                  <span>⌕</span>
                  Find important policies
                </button>
                <button onClick={() => setQuestion('What are the main requirements mentioned in my documents?')}>
                  <span>✓</span>
                  Find key requirements
                </button>
              </div>
            </div>
          ) : (
            <div className="conversation">
              {messages.map((message, index) => (
                <div className={`message ${message.role}`} key={index}>
                  <div className="avatar">
                    {message.role === 'user' ? 'You' : 'AI'}
                  </div>
                  <div className="message-body">
                    <div className="message-label">
                      {message.role === 'user' ? 'You' : 'DocuMind'}
                    </div>
                    <div className="message-content">
                      <ReactMarkdown>
                        {cleanMarkdown(message.content)}
                      </ReactMarkdown>
                    </div>

                    {message.sources?.length > 0 && (() => {
                      const citedIds = [
                        ...new Set(message.content.match(/\[S\d+\]/g) || [])
                      ]

                      const citedSources = message.sources.filter((source) =>
                        citedIds.includes(`[${source.source_id}]`)
                      )

                      return citedSources.length > 0 ? (
                        <div className="sources">
                          <div className="sources-heading">
                            <span>▤</span> Sources cited in this answer
                          </div>
                          {citedSources.map(formatSource)}
                        </div>
                      ) : null
                    })()}
                  </div>
                </div>
              ))}

              {asking && (
                <div className="message assistant">
                  <div className="avatar">AI</div>
                  <div className="message-body">
                    <div className="message-label">DocuMind</div>
                    <div className="typing"><span></span><span></span><span></span> Searching your documents...</div>
                  </div>
                </div>
              )}
              <div ref={chatEnd}></div>
            </div>
          )}
        </section>

        {error && (
          <div className="error-banner">
            <span>{error}</span>
            <button onClick={() => setError('')} aria-label="Dismiss error">×</button>
          </div>
        )}

        <div className="composer-wrap">
          <form className="composer" onSubmit={handleAsk}>
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  handleAsk(event)
                }
              }}
              placeholder="Ask a question about your PDFs..."
              rows="1"
              disabled={asking}
            />
            <button className="send-button" type="submit" disabled={!question.trim() || asking}>
              {asking ? '...' : '↑'}
            </button>
          </form>
          <p className="composer-note">
            AI answers are based on retrieved document content. Always verify important information against the original PDF.
          </p>
        </div>
      </main>
    </div>
  )
}

export default App