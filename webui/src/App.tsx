import { setLanguage, t, useBrowserLanguage, useLanguagePreference } from './i18n'
import { lazy, Suspense, useEffect, useRef, useState, type SubmitEvent } from 'react'
import {
  Activity, ArrowLeft, ArrowRight, Boxes, Eye, EyeOff, FileImage, FileText, Film, Folders, Images, Sparkles,
  KeyRound, Languages, LoaderCircle, LogOut, Menu, UserRound, X,
} from 'lucide-react'
import { ApiError, describeError, request } from './api'
import { Brand, Notice } from './components'
import { HeadingTarget } from './PageHeading'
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
      { id: 'calls', get label() { return t('请求明细') }, icon: Activity },
    ],
  },
  {
    get title() { return t('训练') },
    pages: trainingPages,
  },
] as const

const settingsPages = [
  { id: 'models', get label() { return t('大模型配置') }, icon: Boxes },
  { id: 'prompts', get label() { return t('提示词模板') }, icon: FileText },
  { id: 'mcp-keys', get label() { return t('MCP 密钥管理') }, icon: KeyRound },
] as const

type Page = typeof chapters[number]['pages'][number] | typeof settingsPages[number]
type Section = Page['id']
const navigation = [...chapters.flatMap<Page>((chapter) => chapter.pages), ...settingsPages]

export function loginRetryLabel(seconds: number) {
  if (seconds < 60) return t('{0}后重试', t('{0} 秒', seconds))
  if (seconds < 3600) {
    if (seconds % 60 === 0) return t('{0} 分钟后重试', seconds / 60)
    return t('{0}后重试', t('{0} 分 {1} 秒', Math.floor(seconds / 60), seconds % 60))
  }
  const minutes = Math.ceil(seconds / 60)
  if (minutes % 60 === 0) return t('{0} 小时后重试', minutes / 60)
  return t('{0}后重试', t('{0} 小时 {1} 分', Math.floor(minutes / 60), minutes % 60))
}

function Login({ onAuthenticated }: { onAuthenticated: () => void }) {
  const [password, setPassword] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ApiError | 'connection' | null>(null)
  const [remaining, setRemaining] = useState(0)
  const retryAfter = error instanceof ApiError ? error.retryAfterSeconds : 0
  const disabled = busy || remaining > 0 || !password

  useEffect(() => {
    if (!retryAfter) return
    const until = Date.now() + retryAfter * 1000
    const timer = window.setInterval(() => {
      const seconds = Math.ceil((until - Date.now()) / 1000)
      setRemaining(Math.max(0, seconds))
      if (seconds <= 0) setError(null)
    }, 1000)
    return () => window.clearInterval(timer)
  }, [retryAfter])

  async function signIn(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (disabled) return
    setBusy(true)
    setError(null)
    try {
      await request('/auth/login', { method: 'POST', body: { password } })
      onAuthenticated()
    } catch (failure) {
      setError(failure instanceof ApiError ? failure : 'connection')
      if (failure instanceof ApiError && failure.retryAfterSeconds) {
        setRemaining(failure.retryAfterSeconds)
        setPassword('')
      }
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
          <button className="button primary login-submit" disabled={disabled}>
            {remaining > 0 ? loginRetryLabel(remaining) : busy ? t('正在登录…') : t('登录')}
            {busy ? <LoaderCircle size={18} className="spin" aria-hidden="true" /> : <ArrowRight size={18} aria-hidden="true" />}
          </button>
        </form>
      </div>
    </main>
  )
}

export function readRoute(hash = location.hash): { section: Section; id: string | null } {
  const [, path, id] = hash.split('/')
  if (path === 'training' && id === 'evaluations') return { section: 'training-validation', id: null }
  const section = navigation.find((item) => item.id === path)?.id ?? 'tasks'
  try {
    return { section, id: id ? decodeURIComponent(id) : null }
  } catch {
    return { section, id: null }
  }
}

function LanguagePicker() {
  const value = useLanguagePreference()
  return (
    <label className="language-switch" title={t('界面语言')}>
      <Languages size={18} aria-hidden="true" />
      <span aria-hidden="true">{t('界面语言')}</span>
      <select aria-label={t('界面语言')} value={value} onChange={(event) => {
        const next = event.target.value
        if (next === 'zh-CN' || next === 'en-US' || next === 'auto') setLanguage(next)
      }}>
        <option value="auto">{t('跟随浏览器')}</option>
        <option value="zh-CN" lang="zh-CN">简体中文</option>
        <option value="en-US" lang="en-US">English</option>
      </select>
    </label>
  )
}

export function Workspace({ onSignedOut }: { onSignedOut: () => void }) {
  const [headingTarget, setHeadingTarget] = useState<HTMLDivElement | null>(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const [route, setRoute] = useState(() => readRoute())
  const [returnTo, setReturnTo] = useState('#/tasks')
  const menuButton = useRef<HTMLButtonElement>(null)
  const admin = settingsPages.some((page) => page.id === route.section)
  const trainingPage = trainingPages.find((page) => page.id === route.section)
  const [signingOut, setSigningOut] = useState(false)
  const [signOutError, setSignOutError] = useState('')
  const tasks = useTasks(!admin)

  useEffect(() => {
    const handleRoute = (event: HashChangeEvent) => {
      const previous = new URL(event.oldURL).hash
      const next = readRoute()
      if (settingsPages.some(page => page.id === next.section) &&
          !settingsPages.some(page => page.id === readRoute(previous).section)) {
        setReturnTo(previous || '#/tasks')
      }
      setRoute(next)
      setMenuOpen(false)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', handleRoute)
    return () => window.removeEventListener('hashchange', handleRoute)
  }, [])

  useEffect(() => {
    if (!menuOpen) return
    function dismiss(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setMenuOpen(false)
        menuButton.current?.focus()
      }
    }
    window.addEventListener('keydown', dismiss)
    return () => window.removeEventListener('keydown', dismiss)
  }, [menuOpen])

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
    <div className={admin ? 'workspace admin-workspace' : 'workspace'}>
      {!admin && (
        <aside className="sidebar">
          <a href="#/tasks" className="brand-link" aria-label={t('DiffusionStation for DGX，抽帧任务')}><Brand /></a>
          <button
            className="icon-button menu-toggle" type="button" ref={menuButton}
            aria-label={menuOpen ? t('收起导航') : t('展开导航')}
            aria-expanded={menuOpen} aria-controls="workbench-nav" onClick={() => setMenuOpen(!menuOpen)}
          >
            {menuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
          <nav id="workbench-nav" aria-label={t('工作台导航')} className={menuOpen ? 'expanded' : ''}>
            {chapters.map(({ title, pages }, index) => (
              <section key={pages[0].id} className="chapter" aria-label={title}>
                <h2><span aria-hidden="true">0{index + 1}</span>{title}</h2>
                {pages.map(({ id, label, icon: Icon }) => (
                  <a key={id} href={`#/${id}`} aria-current={route.section === id ? 'page' : undefined}
                    onClick={() => setMenuOpen(false)}>
                    <Icon size={18} strokeWidth={1.8} aria-hidden="true" />{label}
                  </a>
                ))}
              </section>
            ))}
          </nav>
        </aside>
      )}
      <header className="workspace-tools">
        {!admin && <div className="workspace-heading" ref={setHeadingTarget} />}
        {admin && (
          <>
            <a className="back-link" href={returnTo}><ArrowLeft size={17} />{t('返回工作台')}</a>
            <nav className="settings-tabs" aria-label={t('系统配置')}>
              {settingsPages.map(({ id, label, icon: Icon }) => (
                <a key={id} href={`#/${id}`} aria-current={route.section === id ? 'page' : undefined}>
                  <Icon size={17} aria-hidden="true" />{label}
                </a>
              ))}
            </nav>
          </>
        )}
        <div className="workspace-actions">
          <ThemePicker />
          <LanguagePicker />
          {admin ? (
            <button className="sign-out" type="button" aria-label={t('退出登录')} title={t('退出登录')} disabled={signingOut} onClick={signOut}>
              {signingOut ? <LoaderCircle className="spin" size={17} /> : <LogOut size={17} aria-hidden="true" />}
              <span>{t('退出登录')}</span>
            </button>
          ) : (
            <a className="admin-link" href="#/models" aria-label={t('管理员')} title={t('系统配置')}>
              <span className="user-mark"><UserRound size={17} aria-hidden="true" /></span>
              <span>{t('管理员')}</span>
            </a>
          )}
        </div>
      </header>
      <main className="main-area">
        {signOutError && <Notice>{signOutError}</Notice>}
        <HeadingTarget.Provider value={admin ? null : headingTarget}>
          <Suspense fallback={<div className="inline-loading" role="status"><LoaderCircle className="spin" size={18} />{t('加载中…')}</div>}>
            {route.section === 'gallery' && <Gallery tasks={tasks} routeId={route.id} />}
            {route.section === 'caption-collections' && <CollectionManager />}
            {route.section === 'captions' && <CaptionGallery tasks={tasks} routeId={route.id} />}
            {route.section === 'prompts' && <Prompts key={route.id} initialType={route.id} />}
            {route.section === 'calls' && <Calls routeId={route.id} />}
            {route.section === 'models' && <Models />}
            {route.section === 'mcp-keys' && <McpKeys />}
            {trainingPage && <Training key={trainingPage.id} page={trainingPage} routeId={route.id} />}
            {route.section === 'tasks' && <Tasks key="extract" tasks={tasks} taskType="video_extract" />}
            {route.section === 'caption-tasks' && <Tasks key="caption" tasks={tasks} taskType="image_caption" />}
          </Suspense>
        </HeadingTarget.Provider>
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
