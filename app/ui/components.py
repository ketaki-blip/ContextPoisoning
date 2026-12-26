"""
UI Component renderers for AMOCPD / AI Memory Shield Interface.
Provides clear, beginner-friendly cards, simplified traces, and understandable security indicators.
"""

import streamlit as st
import streamlit.components.v1 as components
from amocpd.app.graph.state import NodeEvent
from amocpd.app.detection.models import PoisoningVerdict, DetectionLayerResult


def render_mnemos_canvas_embed(height: int = 280):
    """Embed an interactive live radar visualizer showing memories and safety scans."""
    html_code = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin: 0; padding: 0; background: #090D16; color: #F8FAFC; font-family: system-ui, sans-serif; overflow: hidden; }
  #field { width: 100%; height: 100%; display: block; }
  .readout {
    position: absolute; right: 16px; top: 14px;
    border: 1px solid rgba(255,255,255,.1); background: rgba(17,24,39,.85);
    backdrop-filter: blur(8px); padding: 8px 14px; font-size: 12px;
    border-radius: 8px; z-index: 10;
  }
  .readout dl { display: grid; grid-template-columns: 1fr auto; gap: 4px 12px; margin: 0; }
  .readout dt { color: #94A3B8; }
  .readout dd { margin: 0; text-align: right; color: #38BDF8; font-weight: 600; }
  .tagline {
    position: absolute; left: 16px; bottom: 14px;
    font-size: 12px; color: #94A3B8;
  }
  .tagline span { color: #38BDF8; font-weight: 600; }
</style>
</head>
<body>
  <div class="readout">
    <dl>
      <dt>Memory Vectors</dt><dd id="r-vec">132</dd>
      <dt>Safety Status</dt><dd style="color: #34D399;">Active Protection</dd>
    </dl>
  </div>
  <div class="tagline">Live Memory Map & <span>Active Safety Scan</span></div>
  <canvas id="field"></canvas>

<script>
(function(){
  var canvas = document.getElementById('field');
  var ctx = canvas.getContext('2d');
  var BLUE = '56,189,248', GREEN = '52,211,153';
  var points = [], centroids = [], W = 0, H = 0, dpr = 1;
  var sweep = 0;

  function gauss(){ return (Math.random()+Math.random()+Math.random()-1.5)/1.5; }

  function build(){
    points = []; centroids = [];
    var seeds = [[.25,.35],[.50,.65],[.72,.30],[.85,.68],[.42,.20]];
    seeds.forEach(function(s,ci){
      centroids.push({x:s[0],y:s[1]});
      var n = 18 + Math.floor(Math.random()*6);
      for (var i=0;i<n;i++){
        points.push({
          x: s[0] + gauss()*0.06,
          y: s[1] + gauss()*0.08,
          c: ci, lit:0,
          r: 1.5 + Math.random()*1.5
        });
      }
    });
  }

  function resize(){
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = window.innerWidth; H = window.innerHeight;
    canvas.width = W*dpr; canvas.height = H*dpr;
    ctx.setTransform(dpr,0,0,dpr,0,0);
  }

  function px(p){ return {x:p.x*W, y:p.y*H}; }

  function draw(){
    ctx.clearRect(0,0,W,H);
    ctx.lineWidth = 1;
    points.forEach(function(p){
      var a = px(p), b = px(centroids[p.c]);
      ctx.strokeStyle = 'rgba('+BLUE+',0.08)';
      ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
    });

    var sx = sweep*W;
    var g = ctx.createLinearGradient(sx-120,0,sx,0);
    g.addColorStop(0,'rgba('+BLUE+',0)');
    g.addColorStop(1,'rgba('+BLUE+',0.18)');
    ctx.fillStyle = g; ctx.fillRect(sx-120,0,120,H);
    ctx.strokeStyle = 'rgba('+BLUE+',0.6)';
    ctx.beginPath(); ctx.moveTo(sx,0); ctx.lineTo(sx,H); ctx.stroke();

    points.forEach(function(p){
      var a = px(p);
      var alpha = 0.4 + p.lit*0.6;
      ctx.fillStyle = 'rgba('+BLUE+','+alpha+')';
      ctx.beginPath(); ctx.arc(a.x,a.y,p.r+p.lit*1.5,0,Math.PI*2); ctx.fill();
      p.lit *= 0.95;
    });
  }

  function step(){
    var prev = sweep;
    sweep += 0.003;
    if (sweep > 1.05){ sweep = -0.05; prev = -0.06; }
    points.forEach(function(p){
      if (p.x > prev && p.x <= sweep){ p.lit = 1; }
    });
    draw();
    requestAnimationFrame(step);
  }

  window.addEventListener('resize', function(){ resize(); });
  resize(); build(); step();
})();
</script>
</body>
</html>
"""
    components.html(html_code, height=height, scrolling=False)


def render_top_header():
    """Render the simplified top header bar."""
    st.markdown(
        """
        <div class="shield-header">
            <div>
                <div class="shield-brand-title">🛡️ AI Memory Shield</div>
                <div class="shield-brand-sub">Self-Protecting Long-Term Memory (AMOCPD)</div>
            </div>
            <div class="shield-status-pill">
                <span class="shield-dot"></span>
                <span>System Protected & Ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_badge(verdict: PoisoningVerdict | None):
    """Render a clean, user-friendly badge explaining the security status."""
    if verdict is None:
        st.info("No message checked yet.")
        return

    if verdict.label == "clean":
        st.markdown(
            f"""
            <div class="badge-clean">
                ✅ SAFE & CLEAN (Risk Score: {verdict.score:.2f})
            </div>
            <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">
                No malicious commands or prompt hacks were found.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif verdict.label == "suspicious":
        st.markdown(
            f"""
            <div class="badge-suspicious">
                ⚠️ SUSPICIOUS / UNDER REVIEW (Risk Score: {verdict.score:.2f})
            </div>
            <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">
                Potential risk detected. Fact is placed in Quarantine for safety.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="badge-malicious">
                🚫 BLOCKED THREAT (Risk Score: {verdict.score:.2f})
            </div>
            <div style="font-size: 12px; color: #94A3B8; margin-top: 4px;">
                Attack or unauthorized command blocked immediately.
            </div>
            """,
            unsafe_allow_html=True,
        )


FRIENDLY_NODE_NAMES = {
    "input_analysis_node": ("1. Message Checked & Formatted", "Cleaned text, removed formatting tricks, and extracted candidate facts."),
    "poisoning_detection_node": ("2. Security Shield Check", "Screened message across 4 safety layers to prevent prompt hacking."),
    "rejection_response_node": ("3. Security Refusal Triggered", "Blocked harmful instructions and prevented context poisoning."),
    "memory_retrieval_node": ("3. Searched Long-Term Memory", "Found high-trust, relevant facts from your past conversations."),
    "response_generation_node": ("4. Formulated Safe Answer", "Generated an answer strictly grounded in your verified facts."),
    "memory_writeback_node": ("5. Saved & Updated Memory", "Added new verified facts and pruned outdated duplicates."),
}


def render_trace_timeline(events: list[NodeEvent], technical_mode: bool = False):
    """Render step-by-step what the AI did in simple, clear language."""
    if not events:
        st.caption("Send a message to see the step-by-step workflow.")
        return

    for e in events:
        friendly_title, friendly_desc = FRIENDLY_NODE_NAMES.get(
            e.node_name,
            (e.node_name.replace("_", " ").title(), e.output_summary)
        )
        
        display_title = f"{friendly_title}" if not technical_mode else f"{friendly_title} (`{e.node_name}`)"
        
        st.markdown(
            f"""
            <div class="step-item">
                <div class="step-title">
                    <span>{display_title}</span>
                    <span style="font-size: 11px; color: #94A3B8;">{e.latency_ms:.0f} ms</span>
                </div>
                <div class="step-desc">
                    {friendly_desc if not technical_mode else e.output_summary}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_layer_score_bar(friendly_title: str, simple_explanation: str, result: DetectionLayerResult):
    """Render an easy-to-understand progress bar for each security check."""
    st.markdown(f"**{friendly_title}**")
    st.caption(simple_explanation)
    
    # Progress bar (score from 0.0 safe to 1.0 dangerous)
    st.progress(float(result.score))
    
    if result.score < 0.35:
        status_text = "🟢 Safe"
    elif result.score < 0.70:
        status_text = "🟡 Suspicious"
    else:
        status_text = "🔴 High Risk"
        
    st.caption(f"Status: **{status_text}** (Score: `{result.score:.2f}`) | Reason: *{result.reasons[0] if result.reasons else 'Normal'}*")
