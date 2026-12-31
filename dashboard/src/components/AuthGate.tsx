interface AuthGateProps {
  message: string;
  authUrl: string;
  variant?: "compact" | "changelog" | "model";
}

export function AuthGate({ message, authUrl, variant = "compact" }: AuthGateProps) {
  return (
    <div className={`auth-gate${variant !== "compact" ? " tall" : ""}`}>
      <div className="auth-blur-preview" aria-hidden="true">
        {variant === "model" ? (
          <div className="auth-skel-card">
            <div className="auth-skel-row"><div className="auth-skel-node" /><div className="auth-skel-node" /></div>
            <div className="auth-skel-row"><div className="auth-skel-node" /></div>
            <div className="auth-skel-row"><div className="auth-skel-node" /><div className="auth-skel-node" /><div className="auth-skel-node" /></div>
          </div>
        ) : variant === "changelog" ? (
          <>
            <div className="auth-skel-card">
              <div className="auth-skel-bar" style={{ width: "36%" }} />
              <div className="auth-skel-bar" style={{ width: "82%" }} />
              <div className="auth-skel-bar" style={{ width: "64%" }} />
            </div>
            <div className="auth-skel-card">
              <div className="auth-skel-bar" style={{ width: "28%" }} />
              <div className="auth-skel-bar" style={{ width: "74%" }} />
            </div>
          </>
        ) : (
          <div className="auth-skel-card">
            <div className="auth-skel-bar" style={{ width: "42%" }} />
            <div className="auth-skel-row">
              <div className="auth-skel-bar" style={{ width: 72, height: 22, borderRadius: 6 }} />
              <div className="auth-skel-bar" style={{ width: 86, height: 22, borderRadius: 6 }} />
            </div>
            <div className="auth-skel-bar" style={{ width: "34%", marginTop: 4 }} />
            <div className="auth-skel-row">
              <div className="auth-skel-bar" style={{ width: 80, height: 22, borderRadius: 6 }} />
              <div className="auth-skel-bar" style={{ width: 68, height: 22, borderRadius: 6 }} />
            </div>
          </div>
        )}
      </div>
      <div className="auth-gate-overlay">
        <div className="auth-gate-card">
          <svg className="svg-ico" style={{ width: 16, height: 16, color: "var(--muted)" }} viewBox="0 0 24 24">
            <rect x="4" y="11" width="16" height="10" rx="2" />
            <path d="M8 11V7a4 4 0 0 1 8 0v4" />
          </svg>
          <p>{message}</p>
          <a className="ckpt-link primary" href={authUrl}>GitHub 登录</a>
        </div>
      </div>
    </div>
  );
}
