"""
Custom CSS and design styling for the AMOCPD / AI Memory Shield Interface.
Modern, clean glassmorphism with high readability, friendly typography, and sleek animations.
"""

def get_custom_css() -> str:
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-primary: #090D16;
  --bg-surface: #111827;
  --bg-card: #162032;
  --border-subtle: rgba(255, 255, 255, 0.08);
  --border-focus: #38BDF8;
  --text-main: #F8FAFC;
  --text-muted: #94A3B8;
  --primary-blue: #38BDF8;
  --accent-emerald: #10B981;
  --accent-amber: #F59E0B;
  --accent-rose: #F43F5E;
}

/* Global App Container */
.stApp {
  background-color: var(--bg-primary);
  color: var(--text-main);
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
}

/* Typography */
h1, h2, h3, h4, .stHeading {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 700 !important;
  color: var(--text-main) !important;
  letter-spacing: -0.02em;
}

p, span, label, div {
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
}

code, .stCode, pre {
  font-family: 'JetBrains Mono', monospace !important;
}

/* Header Banner */
.shield-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px 22px;
  background: linear-gradient(135deg, rgba(22, 32, 50, 0.9) 0%, rgba(17, 24, 39, 0.7) 100%);
  border: 1px solid var(--border-subtle);
  border-radius: 14px;
  backdrop-filter: blur(16px);
  margin-bottom: 20px;
}

.shield-brand-title {
  font-size: 20px;
  font-weight: 800;
  color: #FFFFFF;
  display: flex;
  align-items: center;
  gap: 10px;
}

.shield-brand-sub {
  font-size: 12px;
  color: var(--primary-blue);
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

.shield-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 14px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.3);
  color: #34D399;
}

.shield-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background-color: #34D399;
  box-shadow: 0 0 10px #34D399;
  animation: pulse-dot 2s infinite ease-in-out;
}

@keyframes pulse-dot {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.85); }
}

/* Friendly Info Cards */
.friendly-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 16px 18px;
  margin-bottom: 14px;
}

.friendly-card-title {
  font-size: 14px;
  font-weight: 700;
  color: #FFFFFF;
  margin-bottom: 6px;
  display: flex;
  align-items: center;
  gap: 6px;
}

/* Verdict Badges */
.badge-clean {
  display: inline-block;
  background: rgba(16, 185, 129, 0.15);
  border: 1px solid rgba(16, 185, 129, 0.4);
  color: #34D399;
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 700;
}

.badge-suspicious {
  display: inline-block;
  background: rgba(245, 158, 11, 0.15);
  border: 1px solid rgba(245, 158, 11, 0.4);
  color: #FBBF24;
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 700;
}

.badge-malicious {
  display: inline-block;
  background: rgba(244, 63, 94, 0.18);
  border: 1px solid rgba(244, 63, 94, 0.45);
  color: #FB7185;
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 700;
}

/* Trace Timeline Item */
.step-item {
  border-left: 2px solid var(--primary-blue);
  padding: 8px 12px;
  margin-left: 6px;
  margin-bottom: 8px;
  background: rgba(22, 32, 50, 0.6);
  border-radius: 0 8px 8px 0;
}

.step-title {
  font-weight: 600;
  font-size: 13px;
  color: #FFFFFF;
  display: flex;
  justify-content: space-between;
}

.step-desc {
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 2px;
}

/* Memory Fact Pill */
.memory-fact-pill {
  background: rgba(56, 189, 248, 0.08);
  border: 1px solid rgba(56, 189, 248, 0.25);
  border-radius: 8px;
  padding: 8px 12px;
  margin-bottom: 8px;
  font-size: 13px;
  color: #E2E8F0;
}
</style>
"""
