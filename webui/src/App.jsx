import { useEffect, useState } from 'react'
import { Activity, ArrowRight, Cpu, Eye, EyeOff, FileImage, FileText, Film, Images, LoaderCircle, LogOut, Settings2, UserRound } from 'lucide-react'
import { ApiError, describeError, request } from './api.js'
import { Brand, Notice } from './components.jsx'
import Tasks, { useTasks } from './Tasks.jsx'
import Gallery from './Gallery.jsx'
import CaptionGallery from './CaptionGallery.jsx'
import Models from './Models.jsx'
import Prompts from './Prompts.jsx'
import Calls from './Calls.jsx'
import Training from './Training.jsx'

function Login({ onAuthenticated }) {
  const [password, setPassword] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function signIn(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      await request('/auth/login', { method: 'POST', body: { password } })
      onAuthenticated()
    } catch (failure) {
      setError(failure.status === 401 ? '密码不正确。' : describeError(failure, '无法连接服务，请重试。'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="login-page">
      <div className="login-side">
        <Brand />
        <div className="login-art" aria-hidden="true">
          <div className="film-strip">
            <div className="film-still still-one" />
            <div className="film-still still-two" />
            <div className="film-still still-three" />
          </div>
          <div className="film-focus" />
        </div>
      </div>
      <div className="login-body">
        <form className="login-form" onSubmit={signIn}>
          <h1>登录工作台</h1>
          <p className="muted">登录后可创建抽帧任务、阅览图片和检查重复帧。</p>
          {error && <Notice>{error}</Notice>}
          <div className="field">
            <label htmlFor="login-password">登录密码</label>
            <span className="password-field">
              <input
                id="login-password"
                type={visible ? 'text' : 'password'}
                autoComplete="current-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder="输入密码"
                required
              />
              <button
                className="icon-button" type="button"
                aria-label={visible ? '隐藏密码' : '显示密码'}
                onClick={() => setVisible(!visible)}
              >
                {visible ? <EyeOff size={18} aria-hidden="true" /> : <Eye size={18} aria-hidden="true" />}
              </button>
            </span>
          </div>
          <button className="button primary login-submit" disabled={busy || !password}>
            {busy ? '正在登录…' : '登录'}
            {busy ? <LoaderCircle size={18} className="spin" aria-hidden="true" /> : <ArrowRight size={18} aria-hidden="true" />}
          </button>
        </form>
      </div>
    </main>
  )
}

function readRoute() {
  const [, section, id] = window.location.hash.split('/')
  if (section === 'gallery') return { section, id: id || null }
  if (section === 'captions') return { section, id: id ? decodeURIComponent(id) : null }
  if (section === 'calls') return { section, id: id ? decodeURIComponent(id) : null }
  if (section === 'prompts') return { section, id: null }
  if (section === 'models') return { section, id: null }
  if (section === 'training') return { section, id: id || null }
  return { section: 'tasks', id: null }
}

function Workspace({ onSignedOut }) {
  const [route, setRoute] = useState(readRoute)
  const [signingOut, setSigningOut] = useState(false)
  const [signOutError, setSignOutError] = useState('')
  const tasks = useTasks()

  useEffect(() => {
    const handleRoute = () => setRoute(readRoute())
    window.addEventListener('hashchange', handleRoute)
    return () => window.removeEventListener('hashchange', handleRoute)
  }, [])

  async function signOut() {
    setSigningOut(true)
    setSignOutError('')
    try {
      await request('/auth/logout', { method: 'POST' })
      onSignedOut()
    } catch (error) {
      setSignOutError(describeError(error, '退出失败，请重试。'))
      setSigningOut(false)
    }
  }

  return (
    <div className="workspace">
      <aside className="sidebar">
        <a href="#/tasks" className="brand-link" aria-label="帧标工作台，任务列表"><Brand /></a>
        <nav aria-label="工作台导航">
          <a href="#/tasks" className={route.section === 'tasks' ? 'active' : ''} aria-current={route.section === 'tasks' ? 'page' : undefined}>
            <Film size={19} aria-hidden="true" />任务列表
          </a>
          <a href="#/gallery" className={route.section === 'gallery' ? 'active' : ''} aria-current={route.section === 'gallery' ? 'page' : undefined}>
            <Images size={19} aria-hidden="true" />图片阅览
          </a>
          <a href="#/captions" className={route.section === 'captions' ? 'active' : ''} aria-current={route.section === 'captions' ? 'page' : undefined}>
            <FileImage size={19} aria-hidden="true" />标注文件阅览
          </a>
          <a href="#/prompts" className={route.section === 'prompts' ? 'active' : ''} aria-current={route.section === 'prompts' ? 'page' : undefined}>
            <FileText size={19} aria-hidden="true" />提示词模板
          </a>
          <a href="#/calls" className={route.section === 'calls' ? 'active' : ''} aria-current={route.section === 'calls' ? 'page' : undefined}>
            <Activity size={19} aria-hidden="true" />请求明细
          </a>
          <a href="#/models" className={route.section === 'models' ? 'active' : ''} aria-current={route.section === 'models' ? 'page' : undefined}>
            <Settings2 size={19} aria-hidden="true" />模型管理
          </a>
          <a href="#/training" className={route.section === 'training' ? 'active' : ''} aria-current={route.section === 'training' ? 'page' : undefined}>
            <Cpu size={19} aria-hidden="true" />训练中心
          </a>
        </nav>
        <div className="sidebar-foot">
          <div className="sidebar-user">
            <span className="user-mark"><UserRound size={17} aria-hidden="true" /></span>
            <span>管理员</span>
          </div>
          <button className="icon-button" type="button" aria-label="退出登录" title="退出登录" disabled={signingOut} onClick={signOut}>
            <LogOut size={18} aria-hidden="true" />
          </button>
        </div>
      </aside>
      <main className="main-area">
        {signOutError && <Notice>{signOutError}</Notice>}
        {route.section === 'gallery' && <Gallery tasks={tasks} routeId={route.id} />}
        {route.section === 'captions' && <CaptionGallery tasks={tasks} routeId={route.id} />}
        {route.section === 'prompts' && <Prompts />}
        {route.section === 'calls' && <Calls routeId={route.id} />}
        {route.section === 'models' && <Models />}
        {route.section === 'training' && <Training tasks={tasks} />}
        {route.section === 'tasks' && <Tasks tasks={tasks} />}
      </main>
    </div>
  )
}

export default function App() {
  const [session, setSession] = useState('loading')
  const [sessionError, setSessionError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    request('/auth/me', { signal: controller.signal })
      .then(() => setSession('active'))
      .catch((error) => {
        if (controller.signal.aborted) return
        if (error instanceof ApiError && error.status === 401) setSession('anonymous')
        else {
          setSessionError(describeError(error, '无法连接服务，请确认后端已启动。'))
          setSession('error')
        }
      })
    function endSession() { setSession('anonymous') }
    window.addEventListener('session-expired', endSession)
    return () => {
      controller.abort()
      window.removeEventListener('session-expired', endSession)
    }
  }, [attempt])

  if (session === 'active') return <Workspace onSignedOut={() => setSession('anonymous')} />
  if (session === 'anonymous') return <Login onAuthenticated={() => setSession('active')} />

  return (
    <main className="startup">
      <Brand />
      {session === 'loading' ? (
        <p className="inline-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />正在连接…</p>
      ) : (
        <>
          <Notice>{sessionError}</Notice>
          <button className="button secondary" onClick={() => { setSession('loading'); setAttempt(attempt + 1) }}>重试</button>
        </>
      )}
    </main>
  )
}
