\documentclass[11pt, a4paper]{article}
\usepackage[a4paper, margin=2.2cm]{geometry}
\usepackage{fontspec}
\usepackage[english, bidi=basic, provide=*]{babel}
\babelprovide[import, onchar=ids fonts]{english}
\babelfont{rm}{Noto Sans}

\usepackage{amsmath, amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{hyperref}

\definecolor{icmlblue}{RGB}{24, 62, 122}
\definecolor{subtlegray}{RGB}{90, 98, 110}

\hypersetup{
    colorlinks=true,
    linkcolor=icmlblue,
    citecolor=icmlblue,
    urlcolor=icmlblue
}

\setlist[itemize]{nosep, leftmargin=1.4em}
\setlist[enumerate]{nosep, leftmargin=1.4em}

\begin{document}

\begin{center}
    {\LARGE \bfseries \color{icmlblue} GL-VLA: Global-to-Local Retrieval-Augmented VLA \\[0.25em] for Generalizable Test-Time Adaptation \par}
    \vspace{0.8em}
    {\normalsize Research Proposal (ICML Style) \par}
    \vspace{0.4em}
    {\small \color{subtlegray} Target Venues: ICML / ICLR / CoRL \par}
\end{center}

\vspace{0.5em}
\noindent\rule{\textwidth}{0.6pt}
\begin{abstract}
\noindent Retrieval-augmented Vision-Language-Action (VLA) policies adapt to novel tasks by conditioning on a small set of expert demonstrations. Local retrieved segments provide immediate action guidance, but may omit useful information about the structure of the full task. We propose \textbf{GL-VLA}, a minimal extension of RA-VLA on GR00T N1.5 that combines local action-aware retrieval with a \textbf{Global Task Perceiver}. The Perceiver compresses frozen visual features from a complete support demonstration into a compact set of global tokens. A zero-initialized gated cross-attention branch exposes these tokens to the action head while retaining the existing local conditioning and flow initialization. A feature-delta reconstruction objective encourages the compressed representation to retain temporal changes. Frozen visual features are cached during training; global tokens are cached for inference after the model is frozen. Our first study trains on LIBERO-Goal, Object, and Spatial, and evaluates on held-out LIBERO-Long with three support demonstrations per task. The immediate objective is to establish a working global-context policy and compare it with a matched local RA-VLA baseline.
\end{abstract}
\noindent\rule{\textwidth}{0.6pt}
\vspace{0.8em}

\section{Introduction}

Vision-Language-Action (VLA) models combine pretrained visual-language representations with robotic action prediction \cite{bjorck2025gr00t, black2025pi0, kim2024openvla}. Adapting these models to unseen tasks remains challenging. In-Context Imitation Learning (ICIL) addresses this problem by supplying expert demonstrations at deployment without updating policy weights \cite{sridhar2025ricl, zhu2024raea}.

RA-VLA \cite{jang2026ravla} implements this approach through action-aware retrieval, a contextual adherence objective, and cached features from a frozen VLM backbone. Its local segments provide useful immediate guidance, but each segment exposes only a small portion of the supporting demonstration. The lower reported performance on LIBERO-Long motivates investigating whether information about the complete demonstration can improve long-horizon task adaptation. Differences in success across suites alone do not establish the cause of failures.

Our central hypothesis is that \textbf{global demonstration structure can complement local action guidance on unseen tasks}. Inspired by MemoryVAM's Perceiver-based memory compression \cite{jiang2026memoryvam}, we introduce a Global Task Perceiver that summarizes a complete support demonstration and supplies its tokens through gated cross-attention. These tokens represent the expert's task structure; they are distinct from a memory of the agent's ongoing rollout and do not by themselves reveal its current execution stage.

The initial proposal has three concrete objectives:
\begin{itemize}
    \item Add compact global demonstration context to RA-VLA while preserving the existing local retrieval pathway.
    \item Train the global representation with action supervision and an auxiliary feature-delta reconstruction loss, then cache it for deployment.
    \item Establish a controlled first evaluation on \textbf{Goal/Object/Spatial $\rightarrow$ held-out Long}, using the same support demonstrations and rollout conditions for the baseline and GL-VLA.
\end{itemize}

\section{Related Work}

\textbf{In-Context Imitation Learning for VLAs.} RAEA \cite{zhu2024raea}, RICL \cite{sridhar2025ricl}, and RA-VLA \cite{jang2026ravla} condition action generation on expert context supplied at deployment. GL-VLA retains RA-VLA's local action-aware retrieval and studies the additional value of a compressed full-demonstration representation.

\textbf{Trajectory Compression and Episodic Memory.} BehaviorVLA \cite{hu2026behaviorvla} and MemoryVAM \cite{jiang2026memoryvam} motivate representations that summarize temporal structure beyond a single observation. MemoryVAM compresses the agent's episode history and conditions both a video backbone and an action decoder. Our initial setting instead compresses complete \textbf{support demonstrations of novel tasks} and conditions the RA-VLA action head. We draw inspiration from its Perceiver compressor and delta-reconstruction objective without assuming equivalent memory capabilities or benchmark gains.

\textbf{Generalization under Distribution Shifts.} Robustness benchmarks and representation regularization methods \cite{fei2025liberopus, zhou2025liberopro, kim2026rscl, dalal2026anchoralign} motivate a broader study of generalization. The current experiment is limited to clean LIBERO task-suite transfer; robustness to systematic perturbations is outside its scope.

\section{Preliminaries}

Following RA-VLA \cite{jang2026ravla}, we consider language-conditioned robotic manipulation where a policy $\pi_\theta$ maps dual-view RGB observations $V_t$ (third-person and wrist cameras), a language instruction $L$, and proprioceptive state $s_t$ to an action chunk $A_t = [a_t, \dots, a_{t+h-1}] \in \mathbb{R}^{h \times c}$ with horizon $h = 16$.

We adopt \textbf{GR00T N1.5} \cite{bjorck2025gr00t} as our base flow-matching VLA architecture. A frozen VLM backbone $f_\phi$ extracts multimodal features $H_t = f_\phi(V_t, L)$ from an intermediate layer (layer 12), and a Diffusion Transformer (DiT) action head $g_\psi$ (with 16 blocks, including 8 cross-attention blocks) iteratively refines a noisy action chunk $A_t^{(k)}$ ($k \in [0, 1]$) over 4 denoising steps by regressing the target vector field $F_t = A_t - A_t^{(0)}$.

In RA-VLA, a sparse test-time buffer $\mathcal{B}$ stores $N$ expert demonstrations sliced with window $h=16$ and stride $s=4$. Multimodal features $H' = f_\phi(V', L')$ are pre-computed and cached offline. At inference, a lightweight 2-layer Transformer retriever $R(\cdot)$ (trained via DTW-aligned contrastive loss $\mathcal{L}_{\text{align}}$) retrieves top-$K$ local segments $\mathcal{H}_{\text{ret}} = \{H_{\text{ret}}^{(1)}, \dots, H_{\text{ret}}^{(K)}\}$, which are paired layer-wise with $H_t$ across the DiT cross-attention layers. To counter behavioral inertia, RA-VLA optimizes $\mathcal{L}_{\text{rel}} + \lambda_{\text{adhere}} \mathcal{L}_{\text{adhere}}$, where:
\begin{equation}
    \mathcal{L}_{\text{adhere}} = \max\!\big(0,\; m - (\mathcal{L}_{\text{irrel}} - \mathcal{L}_{\text{rel}})\big)
\end{equation}
enforces an MSE margin $m > 0$ between retrieved ($\mathcal{H}_{\text{ret}}$) and randomly sampled ($\mathcal{H}_{\text{rand}}$) segments.

\section{Method: GL-VLA}

GL-VLA extends RA-VLA with global context from complete support demonstrations. The VLM backbone and action-aware retriever remain frozen, while the action head learns to combine global task structure with the existing local guidance.

\subsection{Support Demonstrations and Global Features}

For each task, a support set contains complete expert demonstrations. A retrieved local segment is paired with the global representation of its source demonstration.

We reuse the frozen VLM to obtain visual descriptors from both camera views along each support demonstration. Temporal and view encodings preserve their order and camera identity, producing a sequence $X_{\tau}$ for demonstration $\tau$.

\subsection{Global Task Perceiver}

A Perceiver Resampler uses learned latent queries to compress the complete demonstration into a compact set of global tokens:
\begin{equation}
    G_{\tau}=\operatorname{Perceiver}_{\omega}\!\left(Q_g,X_{\tau}\right)
    \in\mathbb{R}^{K_g\times d_g}.
\end{equation}
The global tokens summarize the expert's overall task structure, while the retrieved local segment supplies immediate guidance. They describe the support demonstration rather than the agent's ongoing rollout history.

\subsection{Gated Global Action Conditioning}

The action head receives global tokens through a gated cross-attention residual alongside its original local conditioning. Let $\bar{S}^{(l+1)}$ denote the hidden state produced by an existing RA-VLA block. The global update is
\begin{equation}
    S^{(l+1)}=\bar{S}^{(l+1)}+
    \tanh(\gamma_l)\,\operatorname{CrossAttn}_{\text{glob}}^{(l)}
    \!\left(\bar{S}^{(l+1)},G_{\tau}\right).
\end{equation}
The gates are initialized at zero, allowing global conditioning to enter gradually while the local and global pathways are trained jointly from pretrained GR00T N1.5.

The existing retrieved-action conditioning and flow initialization are retained.

\subsection{Training Objective}

The action head and the new global modules are trained on the three ID suites. We retain RA-VLA's action-regression and contextual-adherence objectives. Each local context used by the inherited objective is paired with the global representation of its own source demonstration.

An auxiliary feature-delta reconstruction loss $\mathcal{L}_{\text{delta}}$ encourages the global tokens to retain temporal changes within each support demonstration. A reconstruction decoder predicts changes between successive visual descriptors, supervised by their mean squared error.

The total objective is
\begin{equation}
    \mathcal{L}=\mathcal{L}_{\text{rel}}+
    \lambda_{\text{adhere}}\mathcal{L}_{\text{adhere}}+
    \lambda_{\text{delta}}\mathcal{L}_{\text{delta}}.
\end{equation}
Loss weights are selected using ID validation. At deployment, global tokens can be precomputed for the supplied demonstrations without updating policy weights.

\section{Experiments}

The first study tests whether global demonstration context improves RA-VLA on held-out long-horizon tasks.

\subsection{G/O/S-to-Long Protocol}

\begin{itemize}
    \item \textbf{Training and validation:} Use LIBERO-Goal, Object, and Spatial, with disjoint support and query demonstrations.
    \item \textbf{Held-out evaluation:} Evaluate on LIBERO-Long with three fixed expert support demonstrations per task and no policy updates. Long data are excluded from training, normalization fitting, and model selection.
    \item \textbf{Available information:} Complete support demonstrations are available at deployment under the ICIL protocol. Future observations or ground-truth progress from the live query rollout are not available.
\end{itemize}

\subsection{Comparison and Evaluation}

We compare \textbf{local RA-VLA} with \textbf{GL-VLA using local and global demonstration context}. Both initialize from the same pretrained GR00T N1.5 base and train on G/O/S with the same budget. They share the frozen retriever, support demonstrations, and local retrieval buffer.

Evaluation uses 20 trials per task across all ten Long tasks, with the same initial states and rollout conditions for both methods. We report per-task and aggregate success rates to assess the benefit of adding global context.

\begin{thebibliography}{99}
\small
\bibitem{bjorck2025gr00t} J. Bjorck et al. GR00T N1: An Open Foundation Model for Generalist Humanoid Robots. \textit{arXiv:2503.14734}, 2025.
\bibitem{black2025pi0} K. Black et al. $\pi_0$: A Vision-Language-Action Flow Model for General Robot Control. \textit{RSS}, 2025.
\bibitem{dalal2026anchoralign} D. Dalal et al. Generalizable VLA Finetuning via Representation Anchoring and Language-Action Alignment. \textit{arXiv:2607.13429}, 2026.
\bibitem{fei2025liberopus} S. Fei et al. LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models. \textit{arXiv:2510.13626}, 2025.
\bibitem{hu2026behaviorvla} B. Hu et al. From Abstraction to Instantiation: Learning Behavioral Representation for Vision-Language-Action Model. \textit{ICML}, 2026.
\bibitem{jang2026ravla} S. Jang et al. RA-VLA: Retrieval-Augmented VLA for Test-Time Adaptation. \textit{ICML}, 2026.
\bibitem{jiang2026memoryvam} Y. Jiang et al. MemoryVAM: Integrating Memory into Video Action Model for Robot Manipulation. \textit{CoRL}, 2026.
\bibitem{kim2024openvla} M. J. Kim et al. OpenVLA: An Open-Source Vision-Language-Action Model. \textit{CoRL}, 2024.
\bibitem{kim2026rscl} T. Kim et al. Contrastive Representation Regularization for Vision-Language-Action Models. \textit{ICML}, 2026.
\bibitem{liu2023libero} B. Liu et al. LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. \textit{NeurIPS}, 2023.
\bibitem{sridhar2025ricl} K. Sridhar et al. RICL: Adding In-Context Adaptability to Pre-Trained Vision-Language-Action Models. \textit{CoRL}, 2025.
\bibitem{zhou2025liberopro} X. Zhou et al. LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization. \textit{arXiv:2510.03827}, 2025.
\bibitem{zhu2024raea} Y. Zhu et al. Retrieval-Augmented Embodied Agents. \textit{CVPR}, 2024.
\end{thebibliography}

\end{document}
