import { t, useBrowserLanguage } from './i18n'
import { lazy, Suspense, useEffect, useState, type SubmitEvent } from 'react'
import {
  Activity, ArrowRight, Boxes, Eye, EyeOff, FileImage, FileText, Film, Folders, Images, Sparkles,
  KeyRound, LoaderCircle, LogOut, Menu, UserRound, X,
} from 'lucide-react'
import { ApiError, describeError, request } from './api'
import { Brand, Notice } from './components'
import Tasks, { useTasks } from './Tasks'
import ThemePicker from './ThemePicker'
import { trainingPages } from './training/navigation'

const Gallery = lazy(() => import('./Gallery'))
const CollectionManager = lazy(() => import('./CollectionManager'))
const CaptionGallery = lazy(() => import('./CaptionGallery'))
const Models = lazy(() => import('./Models'))
const Prompts = lazy(() => import('./Prompts'))
const Calls = lazy(() => import('./Calls'))
const Training = lazy(() => import('./Training'))
const McpKeys = lazy(() => import('./McpKeys'))

const chapters = [
  {
    get title() { return t('切片') },
    pages: [
      { id: 'tasks', get label() { return t('抽帧任务') }, icon: Film },
      { id: 'gallery', get label() { return t('图片阅览') }, icon: Images },
    ],
  },
  {
    get title() { return t('标注') },
    pages: [
      { id: 'caption-tasks', get label() { return t('标注任务') }, icon: Sparkles },
      { id: 'caption-collections', get label() { return t('标注集合管理') }, icon: Folders },
      { id: 'captions', get label() { return t('标注阅览') }, icon: FileImage },
      { id: 'prompts', get label() { return t('提示词模板') }, icon: FileText },
      { id: 'calls', get label() { return t('请求明细') }, icon: Activity },
      { id: 'models', get label() { return t('模型管理') }, icon: Boxes },
    ],
  },
  {
    get title() { return t('训练') },
    pages: trainingPages,
  },
  {
    get title() { return t('系统管理') },
    pages: [{ id: 'mcp-keys', get label() { return t('MCP 密钥管理') }, icon: KeyRound }],
  },
] as const

type Page = typeof chapters[number]['pages'][number]
type Section = Page['id']
const navigation = chapters.flatMap<Page>((chapter) => chapter.pages)

function Login({ onAuthenticated }: { onAuthenticated: () => void }) {
  const [password, setPassword] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ApiError | 'connection' | null>(null)

  async function signIn(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await request('/auth/login', { method: 'POST', body: { password } })
      onAuthenticated()
    } catch (failure) {
      setError(failure instanceof ApiError ? failure : 'connection')
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="login-page">
      <div className="login-body">
        <form className="login-form" onSubmit={signIn}>
          <h1><Brand /></h1>
          {error && <Notice>{error === 'connection' ? t('无法连接服务，请重试。')
            : error.status === 401 ? t('密码不正确。') : error.message}</Notice>}
          <div className="field">
            <label htmlFor="login-password">{t('登录密码')}</label>
            <span className="password-field">
              <input
                id="login-password"
                type={visible ? 'text' : 'password'}
                autoComplete="current-password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder={t('输入密码')}
                required
              />
              <button
                className="icon-button" type="button"
                aria-label={visible ? t('隐藏密码') : t('显示密码')}
                onClick={() => setVisible(!visible)}
              >
                {visible ? <EyeOff size={18} aria-hidden="true" /> : <Eye size={18} aria-hidden="true" />}
              </button>
            </span>
          </div>
          <button className="button primary login-submit" disabled={busy || !password}>
            {busy ? t('正在登录…') : t('登录')}
            {busy ? <LoaderCircle size={18} className="spin" aria-hidden="true" /> : <ArrowRight size={18} aria-hidden="true" />}
          </button>
        </form>
      </div>
    </main>
  )
}

function readRoute(): { section: Section; id: string | null } {
  const [, path, id] = location.hash.split('/')
  const section = navigation.find((item) => item.id === path)?.id ?? 'tasks'
  try {
    return { section, id: id ? decodeURIComponent(id) : null }
  } catch {
    return { section, id: null }
  }
}

export function Workspace({ onSignedOut }: { onSignedOut: () => void }) {
  const [menuOpen, setMenuOpen] = useState(false)
  const [route, setRoute] = useState(readRoute)
  const trainingPage = trainingPages.find((page) => page.id === route.section)
  const [signingOut, setSigningOut] = useState(false)
  const [signOutError, setSignOutError] = useState('')
  const tasks = useTasks()

  useEffect(() => {
    const handleRoute = () => {
      setRoute(readRoute())
      setMenuOpen(false)
      window.scrollTo(0, 0)
    }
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
      setSignOutError(describeError(error, t('退出失败，请重试。')))
      setSigningOut(false)
    }
  }

  return (
    <div className="workspace">
      <aside className="sidebar">
        <a href="#/tasks" className="brand-link" aria-label={t('DiffusionStation for DGX，抽帧任务')}><Brand /></a>
        <button
          className="icon-button menu-toggle" aria-label={menuOpen ? t('收起导航') : t('展开导航')}
          aria-expanded={menuOpen} aria-controls="workbench-nav" onClick={() => setMenuOpen(!menuOpen)}
        >
          {menuOpen ? <X size={20} /> : <Menu size={20} />}
        </button>
        <nav id="workbench-nav" aria-label={t('工作台导航')} className={menuOpen ? 'expanded' : ''}>
          {chapters.map(({ title, pages }, index) => (
            <section key={pages[0].id} className="chapter" aria-label={title}>
              <h2><span aria-hidden="true">0{index + 1}</span>{title}</h2>
              {pages.map(({ id, label, icon: Icon }) => (
                <a key={id} href={`#/${id}`} onClick={() => setMenuOpen(false)}
                  aria-current={route.section === id ? 'page' : undefined}>
                  <Icon size={18} strokeWidth={1.8} aria-hidden="true" />{label}
                </a>
              ))}
            </section>
          ))}
        </nav>
        <ThemePicker />
        <div className="sidebar-foot">
          <div className="sidebar-user">
            <span className="user-mark"><UserRound size={17} aria-hidden="true" /></span>
            <span>{t('管理员')}</span>
          </div>
          <button className="icon-button" type="button" aria-label={t('退出登录')} title={t('退出登录')} disabled={signingOut} onClick={signOut}>
            <LogOut size={18} aria-hidden="true" />
          </button>
        </div>
      </aside>
      <main className="main-area">
        {signOutError && <Notice>{signOutError}</Notice>}
        <Suspense fallback={<div className="inline-loading" role="status"><LoaderCircle className="spin" size={18} />{t('加载中…')}</div>}>
          {route.section === 'gallery' && <Gallery tasks={tasks} routeId={route.id} />}
          {route.section === 'caption-collections' && <CollectionManager />}
          {route.section === 'captions' && <CaptionGallery tasks={tasks} routeId={route.id} />}
          {route.section === 'prompts' && <Prompts />}
          {route.section === 'calls' && <Calls routeId={route.id} />}
          {route.section === 'models' && <Models />}
          {route.section === 'mcp-keys' && <McpKeys />}
          {trainingPage && <Training key={trainingPage.id} page={trainingPage} routeId={route.id} />}
          {route.section === 'tasks' && <Tasks key="extract" tasks={tasks} taskType="video_extract" />}
          {route.section === 'caption-tasks' && <Tasks key="caption" tasks={tasks} taskType="image_caption" />}
        </Suspense>
      </main>
    </div>
  )
}

export default function App() {
  useBrowserLanguage()
  const [session, setSession] = useState<'loading' | 'active' | 'anonymous' | 'error'>('loading')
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
          setSessionError(describeError(error, t('无法连接服务，请确认后端已启动。')))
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
        <p className="inline-loading" role="status"><LoaderCircle className="spin" size={18} aria-hidden="true" />{t('正在连接…')}</p>
      ) : (
        <>
          <Notice>{sessionError}</Notice>
          <button className="button secondary" onClick={() => { setSession('loading'); setAttempt(attempt + 1) }}>{t('重试')}</button>
        </>
      )}
    </main>
  )
}
