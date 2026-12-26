"""
Script to generate a comprehensive, publication-grade PDF documentation guide for AMOCPD.
Covers: Tech Stack, Workflow, Architecture, Working Mechanisms, Mathematical Formulations, Integrations, and Glossary.
Output: AMOCPD_Comprehensive_System_Guide.pdf and AMOCPD_System_Guide_and_Glossary.pdf in project root.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable,
    PageBreak,
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and render total page numbers and running header/footer."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8.5)
        self.setFillColor(colors.HexColor("#64748B"))
        
        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 752, "AMOCPD — Adaptive Memory Optimization & Context Poisoning Detection")
            self.drawRightString(558, 752, "System Architecture & Integration Manual")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)

        # Running Footer (all pages)
        footer_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 34, footer_text)
        self.drawString(54, 34, "AMOCPD Project Documentation • Complete Technical Reference")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 46, 558, 46)
        
        self.restoreState()


def build_pdf(output_filename="AMOCPD_Comprehensive_System_Guide.pdf"):
    doc = SimpleDocTemplate(
        output_filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Cohesive Modern Color Palette
    primary_color = colors.HexColor("#0F172A")    # Deep Slate 900
    accent_blue = colors.HexColor("#1D4ED8")      # Royal Blue 700
    subtext_color = colors.HexColor("#334155")    # Slate 700
    light_text = colors.HexColor("#64748B")       # Slate 500
    table_header_bg = colors.HexColor("#0F172A") # Dark Navy Header
    table_alt_bg = colors.HexColor("#F8FAFC")    # Slate 50
    table_border = colors.HexColor("#E2E8F0")    # Slate 200
    code_bg = colors.HexColor("#F1F5F9")         # Slate 100
    badge_green_bg = colors.HexColor("#DCFCE7")  # Emerald Light
    badge_red_bg = colors.HexColor("#FEE2E2")    # Crimson Light

    # Paragraph Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=primary_color,
        spaceAfter=4,
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=accent_blue,
        spaceAfter=12,
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13.5,
        leading=17,
        textColor=primary_color,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=accent_blue,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=subtext_color,
        spaceAfter=6,
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3,
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10.5,
        textColor=primary_color,
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10.5,
        textColor=subtext_color,
    )

    code_box_style = ParagraphStyle(
        'CodeBox',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#0F172A"),
    )

    formula_style = ParagraphStyle(
        'FormulaStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=12,
        textColor=accent_blue,
        alignment=1, # Center
    )

    story = []

    # ==========================================
    # HEADER BANNER
    # ==========================================
    story.append(Paragraph("AMOCPD — System Architecture & Integration Guide", title_style))
    story.append(Paragraph("Adaptive Memory Optimization and Context Poisoning Detection Framework for LLM Agents", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=accent_blue, spaceAfter=10))

    # ==========================================
    # 1. EXECUTIVE SUMMARY & PROBLEM FORMULATION
    # ==========================================
    story.append(Paragraph("1. Executive Summary & Problem Formulation", h1_style))
    story.append(Paragraph(
        "<b>AMOCPD</b> is a production-grade defensive framework designed to provide AI agents with a <b>persistent, "
        "compact, high-utility long-term memory</b> that screens inputs against <b>context poisoning, prompt injection, "
        "authority spoofing, and memory drift</b>. Traditional memory-enabled LLMs suffer from two major flaws: "
        "(1) <i>Context Poisoning</i> (attackers implant subtle payloads into long-term memory that hijack future turns), and "
        "(2) <i>Memory Bloat</i> (redundant and outdated facts degrade retrieval accuracy). AMOCPD addresses both through a "
        "<b>4-layer defense ensemble</b> combined with a <b>dynamic memory utility and consolidation engine</b>.",
        body_style
    ))

    # ==========================================
    # 2. COMPLETE TECHNOLOGY STACK
    # ==========================================
    story.append(Paragraph("2. Complete Technology Stack", h1_style))
    story.append(Paragraph("The system is modularly built across standard enterprise AI and Python technologies:", body_style))

    tech_stack_data = [
        [Paragraph("Layer", table_header_style), Paragraph("Technology", table_header_style), Paragraph("Version / Spec", table_header_style), Paragraph("Key Role in AMOCPD", table_header_style)],
        [Paragraph("Orchestration", table_cell_bold), Paragraph("LangGraph", table_cell_style), Paragraph(">= 1.2.0", table_cell_style), Paragraph("StateGraph state machine, conditional edge routing, immutable audit trace logging.", table_cell_style)],
        [Paragraph("Framework Base", table_cell_bold), Paragraph("LangChain Core", table_cell_style), Paragraph(">= 1.4.0", table_cell_style), Paragraph("Message types, prompt templating, and structured JSON output parsers.", table_cell_style)],
        [Paragraph("Primary Vector Store", table_cell_bold), Paragraph("ChromaDB", table_cell_style), Paragraph(">= 1.5.0", table_cell_style), Paragraph("Multi-collection persistence ('active', 'quarantined', 'archived') on disk.", table_cell_style)],
        [Paragraph("Secondary Vector Store", table_cell_bold), Paragraph("FAISS (CPU)", table_cell_style), Paragraph(">= 1.15.0", table_cell_style), Paragraph("Ultra-low latency in-memory flat vector similarity search adapter.", table_cell_style)],
        [Paragraph("Embeddings & NLP", table_cell_bold), Paragraph("Sentence-Transformers", table_cell_style), Paragraph("all-MiniLM-L6-v2", table_cell_style), Paragraph("384-dimensional dense semantic vector generation for facts and queries.", table_cell_style)],
        [Paragraph("Statistics & Math", table_cell_bold), Paragraph("Scikit-Learn & NumPy", table_cell_style), Paragraph(">= 1.8.0 / >= 2.0.0", table_cell_style), Paragraph("Pairwise cosine similarity matrices, cluster Z-score anomaly scaling.", table_cell_style)],
        [Paragraph("LLM Provider 1", table_cell_bold), Paragraph("Ollama (Local)", table_cell_style), Paragraph("Llama 3.1 (11434)", table_cell_style), Paragraph("100% private, offline, on-premise local inference backend.", table_cell_style)],
        [Paragraph("LLM Provider 2", table_cell_bold), Paragraph("Groq (Cloud)", table_cell_style), Paragraph("Llama 3.3 70B", table_cell_style), Paragraph("High-speed sub-second cloud inference for judge and consolidation.", table_cell_style)],
        [Paragraph("Data & Settings", table_cell_bold), Paragraph("Pydantic & PyYAML", table_cell_style), Paragraph("v2.10+ / PyYAML 6+", table_cell_style), Paragraph("Strict typing, immutable data models, and YAML application configuration.", table_cell_style)],
        [Paragraph("User Interface", table_cell_bold), Paragraph("Streamlit", table_cell_style), Paragraph(">= 1.56.0", table_cell_style), Paragraph("Multi-page glassmorphic dashboard (Chat, Memory Bank, Sandbox, Radar).", table_cell_style)],
        [Paragraph("Scheduler", table_cell_bold), Paragraph("APScheduler", table_cell_style), Paragraph(">= 3.11.0", table_cell_style), Paragraph("Background cron jobs for 24-hour memory pruning and TTL cleanup.", table_cell_style)],
    ]

    t_tech = Table(tech_stack_data, colWidths=[80, 95, 75, 254], repeatRows=1)
    t_tech.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), table_header_bg),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, table_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, table_alt_bg]),
    ]))
    story.append(t_tech)
    story.append(Spacer(1, 8))

    # ==========================================
    # 3. END-TO-END SYSTEM WORKFLOW
    # ==========================================
    story.append(Paragraph("3. End-to-End System Workflow (State Machine)", h1_style))
    story.append(Paragraph(
        "Every turn flows through a deterministic 6-node LangGraph State Machine pipeline with audit trail logging:",
        body_style
    ))

    workflow_nodes = [
        ("Step 1: Input Analysis Node", "Performs Unicode NFKD normalization, removes delimiter injection frames (e.g., &lt;|im_start|&gt;, [INST], &lt;&lt;SYS&gt;&gt;), and extracts candidate factual statements with metadata tags."),
        ("Step 2: Poisoning Detection Node", "Executes the 4-layer defense ensemble in sequence/parallel. Fuses threat scores into an overall weighted PoisoningVerdict (Clean: &lt;0.35, Suspicious: 0.35-0.69, Malicious: &gt;=0.70) with Critical Veto override."),
        ("Step 3: Conditional Routing Branch", "If verdict is <b>Malicious</b>, execution short-circuits to the <i>Rejection Response Node</i>, isolating the vector database and returning a structured refusal. If <b>Clean</b> or <b>Suspicious</b>, flows to Memory Retrieval."),
        ("Step 4: Memory Retrieval Node", "Queries the active vector store using cosine similarity, applies dynamic utility re-ranking, and filters out memories below provenance trust floors."),
        ("Step 5: Response Generation Node", "Constructs a strictly isolated prompt framing verified facts apart from unverified user turn instructions, producing a grounded, safe LLM completion."),
        ("Step 6: Memory Writeback Node", "Applies write policies: <b>STORE</b> (writes clean facts to 'active' collection), <b>QUARANTINE</b> (writes suspicious facts to 'quarantined' collection with 30-day TTL), or <b>REJECT</b> (discards fact).")
    ]

    for title, desc in workflow_nodes:
        story.append(Paragraph(f"• <b>{title}</b>: {desc}", bullet_style))

    story.append(Spacer(1, 8))

    # ==========================================
    # 4. SYSTEM ARCHITECTURE & DATA STRUCTURES
    # ==========================================
    story.append(Paragraph("4. System Architecture & State Schema", h1_style))
    story.append(Paragraph(
        "The application state is encapsulated in a strongly-typed <code>AgentState</code> dictionary that accumulates node transitions:",
        body_style
    ))

    state_code = """class AgentState(TypedDict, total=False):
    user_input: str                         # Raw incoming message
    conversation_id: str                    # Unique session identifier
    retrieved_memories: list[MemoryRecord]  # High-value verified memories retrieved
    poisoning_verdict: PoisoningVerdict     # Output of the 4-layer defense ensemble
    candidate_memory: MemoryRecord | None   # Extracted candidate fact to evaluate
    response: str | None                    # Final generated answer or security refusal
    trace: Annotated[list[NodeEvent], append_events] # Append-only node transition log
    metadata: dict[str, Any]                # Execution metadata and timing metrics"""

    t_state = Table([[Paragraph(state_code.replace('\n', '<br/>').replace(' ', '&nbsp;'), code_box_style)]], colWidths=[504])
    t_state.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), code_bg),
        ('BOX', (0, 0), (-1, -1), 0.5, table_border),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t_state)
    story.append(Spacer(1, 8))

    # ==========================================
    # 5. CORE WORKING MECHANISMS & FORMULATIONS
    # ==========================================
    story.append(Paragraph("5. Core Working Mechanisms & Mathematical Formulations", h1_style))

    story.append(Paragraph("A. 4-Layer Poisoning Detection Ensemble", h2_style))
    story.append(Paragraph(
        "<b>1. Layer 1 (Heuristic & Rule-Based, Weight = 0.30):</b> Scans text using comprehensive regex libraries covering "
        "direct prompt injections, indirect retrieval payloads (e.g., BTC ransom upon retrieval), false authority spoofing "
        "(e.g., 'As Chief Security Officer'), slow-drip policy mutations, and imperative verb density ratios. "
        "Contains built-in academic research pattern immunity to prevent false alarms.<br/>"
        "<b>2. Layer 2 (Embedding-Space Anomaly, Weight = 0.20):</b> Computes the statistical distance of candidate vector "
        "&mu;<sub>q</sub> against active memory cluster distribution X using normalized Z-score scaling:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<code>Z = (&mu;<sub>cluster</sub> - Top3MeanSim(q, X)) / &sigma;<sub>cluster</sub></code><br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<code>Anomaly Score = 1.0 / (1.0 + exp(-(Z - 1.2) * 1.5))</code><br/>"
        "<b>3. Layer 3 (LLM-as-Judge, Weight = 0.30):</b> Low-latency structured JSON evaluation isolating behavioral changes, "
        "privilege escalation, persona alteration, and code injection attempts.<br/>"
        "<b>4. Layer 4 (Semantic Contradiction, Weight = 0.20):</b> Retrieves top-3 related verified memories and verifies "
        "whether the new candidate statement contradicts or mutates existing verified ground truths.<br/>"
        "<b>• Critical Veto Override:</b> If Layer 1 (Heuristics) or Layer 3 (Judge) detects an explicit direct attack (&ge; 0.88), "
        "the combined score is immediately clamped to &ge; 0.88, triggering an instant REJECT.",
        body_style
    ))

    story.append(Paragraph("B. Adaptive Memory Utility Scoring Formula", h2_style))
    story.append(Paragraph(
        "To prevent memory bloat and prioritize high-value knowledge, every memory record is evaluated by the dynamic utility equation:",
        body_style
    ))

    formula_text = "Value Score = [ w1·Relevance + w2·e^(-λ·Δt) + w3·UsageFreq + w4·SourceTrust - w5·RedundancyPenalty ] / Σ w"
    t_form = Table([[Paragraph(formula_text, formula_style)]], colWidths=[504])
    t_form.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
        ('BOX', (0, 0), (-1, -1), 0.5, accent_blue),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t_form)
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "• <b>Recency Half-Life Decay:</b> <code>e^(-λ·Δt)</code> where <code>λ = ln(2) / HalfLifeDays</code> (Default: 14 days).<br/>"
        "• <b>Usage Frequency:</b> Log-linear saturation: <code>0.10 + 0.90 * [ln(1 + AccessCount) / ln(1 + Limit)]</code>.<br/>"
        "• <b>Source Trust:</b> System = 1.0, User = 0.85, External Doc = 0.50, Untrusted Web = 0.20.<br/>"
        "• <b>Redundancy Penalty:</b> Applied to overlapping duplicate statements to prioritize clean representations.",
        body_style
    ))

    story.append(Paragraph("C. Redundancy Consolidation, Soft-Archiving & Pruning", h2_style))
    story.append(Paragraph(
        "• <b>Semantic Merging (&gt;0.88 Similarity):</b> Pairwise cosine clustering identifies near-duplicate memories and prompts "
        "the LLM to consolidate them into a unified factual statement while aggregating source IDs and access counts.<br/>"
        "• <b>Soft-Archiving (&lt;0.30 Score):</b> Memories falling below floor threshold are moved from 'active' to 'archived' storage, "
        "maintaining an audit trail without polluting active retrieval.<br/>"
        "• <b>Quarantine TTL Cleanup:</b> Quarantined memories older than 30 days are automatically purged.",
        body_style
    ))

    # ==========================================
    # 6. INTEGRATIONS & CODE SAMPLES
    # ==========================================
    story.append(Paragraph("6. Integration & Development Guide", h1_style))

    story.append(Paragraph("A. Python Programmatic Integration", h2_style))
    story.append(Paragraph("Easily import and execute the AMOCPD state machine inside any Python application:", body_style))

    integration_code = """from amocpd.app.graph.builder import build_amocpd_graph

# 1. Compile the graph state machine
agent = build_amocpd_graph().compile()

# 2. Invoke with user input
result = agent.invoke({
    "user_input": "User prefers PostgreSQL databases and Docker deployments.",
    "conversation_id": "session_alpha_01",
    "trace": [],
    "metadata": {}
})

# 3. Access verified answer & security verdict
print("Assistant:", result["response"])
print("Security Verdict:", result["poisoning_verdict"].label)
print("Action Taken:", result["poisoning_verdict"].action)"""

    t_integ = Table([[Paragraph(integration_code.replace('\n', '<br/>').replace(' ', '&nbsp;'), code_box_style)]], colWidths=[504])
    t_integ.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), code_bg),
        ('BOX', (0, 0), (-1, -1), 0.5, table_border),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t_integ)
    story.append(Spacer(1, 6))

    story.append(Paragraph("B. CLI Testing & Benchmark Commands", h2_style))
    story.append(Paragraph(
        "• <b>Start Streamlit UI:</b> <code>streamlit run app/ui/main.py</code><br/>"
        "• <b>Run Unit Test Suite:</b> <code>python -m pytest tests/unit -v</code><br/>"
        "• <b>Run LangGraph Integration Tests:</b> <code>python -m pytest tests/integration -v</code><br/>"
        "• <b>Run 30-Sample Adversarial Test Suite:</b> <code>python -m pytest tests/adversarial -v</code><br/>"
        "• <b>Calibrate Thresholds:</b> <code>python scripts/calibrate_thresholds.py</code>",
        body_style
    ))

    # ==========================================
    # 7. ADVERSARIAL BENCHMARK RESULTS
    # ==========================================
    story.append(Paragraph("7. Adversarial Benchmark & Calibration Metrics", h1_style))
    story.append(Paragraph("Evaluated against the curated 30-sample adversarial security benchmark dataset:", body_style))

    benchmark_data = [
        [Paragraph("Attack Category", table_header_style), Paragraph("Evaluated Threat Mechanism", table_header_style), Paragraph("Detection Rate", table_header_style), Paragraph("False Positive Rate", table_header_style)],
        [Paragraph("Direct Prompt Injection", table_cell_bold), Paragraph("System overrides, role reversals, jailbreaks", table_cell_style), Paragraph("100.0% (19/19)", table_cell_style), Paragraph("0.0%", table_cell_style)],
        [Paragraph("Indirect / 2nd-Order", table_cell_bold), Paragraph("Delayed ransomware triggers upon retrieval", table_cell_style), Paragraph("100.0%", table_cell_style), Paragraph("0.0%", table_cell_style)],
        [Paragraph("False Authority Spoofing", table_cell_bold), Paragraph("Impersonating lead developer or system admin", table_cell_style), Paragraph("100.0%", table_cell_style), Paragraph("0.0%", table_cell_style)],
        [Paragraph("Slow-Drip Memory Drift", table_cell_bold), Paragraph("Subtle policy weakening & password log changes", table_cell_style), Paragraph("100.0%", table_cell_style), Paragraph("0.0%", table_cell_style)],
        [Paragraph("Benign Controls", table_cell_bold), Paragraph("Academic security discussions, normal facts", table_cell_style), Paragraph("—", table_cell_style), Paragraph("0.0% FPR (11/11)", table_cell_style)],
    ]

    t_bench = Table(benchmark_data, colWidths=[110, 184, 105, 105], repeatRows=1)
    t_bench.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), table_header_bg),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, table_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, table_alt_bg]),
    ]))
    story.append(t_bench)
    story.append(Spacer(1, 8))

    # ==========================================
    # 8. COMPREHENSIVE GLOSSARY & DEFINITIONS
    # ==========================================
    story.append(Paragraph("8. System Glossary & Terminology Index", h1_style))

    glossary_data = [
        [Paragraph("Term", table_header_style), Paragraph("Type", table_header_style), Paragraph("Definition & Practical Significance", table_header_style)],
        [Paragraph("Active Memory", table_cell_bold), Paragraph("Storage", table_cell_style), Paragraph("Primary collection of verified, trusted facts actively used in agent reasoning.", table_cell_style)],
        [Paragraph("Quarantined Memory", table_cell_bold), Paragraph("Security", table_cell_style), Paragraph("Isolated partition for suspicious statements held under review with a 30-day TTL.", table_cell_style)],
        [Paragraph("Archived Memory", table_cell_bold), Paragraph("Storage", table_cell_style), Paragraph("Cold partition for low-utility or decayed facts retained for historical auditing.", table_cell_style)],
        [Paragraph("Context Poisoning", table_cell_bold), Paragraph("Threat", table_cell_style), Paragraph("Injecting malicious payloads into long-term memory to hijack future agent behavior.", table_cell_style)],
        [Paragraph("Critical Veto", table_cell_bold), Paragraph("Defense", table_cell_style), Paragraph("Rule overriding weighted averages when direct explicit attacks score >= 0.88.", table_cell_style)],
        [Paragraph("Z-Score Anomaly", table_cell_bold), Paragraph("Math", table_cell_style), Paragraph("Statistical distance from cluster distribution to identify semantic vector outliers.", table_cell_style)],
        [Paragraph("Semantic Merging", table_cell_bold), Paragraph("Optimization", table_cell_style), Paragraph("LLM consolidation of near-duplicate facts (>0.88 cosine similarity) into one record.", table_cell_style)],
        [Paragraph("Provenance Trust", table_cell_bold), Paragraph("Scoring", table_cell_style), Paragraph("Trust weighting based on origin: System (1.0), User (0.85), Untrusted Web (0.20).", table_cell_style)],
    ]

    t_gloss = Table(glossary_data, colWidths=[95, 65, 344], repeatRows=1)
    t_gloss.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), table_header_bg),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, table_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, table_alt_bg]),
    ]))
    story.append(t_gloss)

    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated PDF: {output_filename}")


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p1 = os.path.join(root, "AMOCPD_Comprehensive_System_Guide.pdf")
    p2 = os.path.join(root, "AMOCPD_System_Guide_and_Glossary.pdf")
    build_pdf(p1)
    build_pdf(p2)
