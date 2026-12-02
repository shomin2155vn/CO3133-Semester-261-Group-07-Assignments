# AI Usage Disclosure

<a id="sec:ai_usage"></a>

The group takes full responsibility for all submitted code, numerical results, figures, claims, and text. AI tools supported learning, reviewing and refining member-written code and drafts, building skeleton pages, and language editing. Group members reviewed the adopted suggestions and verified them against the implementation, experimental outputs, and assignment requirements. All reported experimental results were obtained from runs executed by the group, and result figures were produced from those outputs. AI assistance with code or presentation did not replace the execution of experiments or provide fabricated data or results. The following records describe the scope of AI assistance and the corresponding student verification.

## Review and Refinement of the Training and Evaluation Pipeline

- **Tool:** Google Antigravity (Gemini).

- **Used by:** Lê Nguyễn Gia Phúc.

- **Development stage:** Pipeline review, refinement, and debugging (Milestone 1–2).

- **Task:** Review and refine the member-written CrisisMMD Humanitarian multimodal classification pipeline covering `image_only`, `text_only`, `concat_fusion`, and `cross_attn_fusion` with frozen FP32 ResNet-18 and DistilBERT encoders. Document how to verify the leakage-filtered dataset splits, reload saved checkpoints from Google Drive or GitHub, and reproduce all reported three-seed results and ablations.

- **Prompt summary:** Provided the existing member-written CrisisMMD pipeline along with the required workflow covering EDA, leakage-free data splitting, deterministic image/text preprocessing, frozen FP32 feature caching, multi-seed training, evaluation metrics, checkpoint selection, modality support/conflict analysis, and test-time modality-shuffle ablation. Requested code review, simplification of notebook cells, explanations of technical issues, and reproducibility improvements for checkpoint storage, dependency pinning, and output organization.

- **AI contribution:** Reviewed the supplied pipeline and helped refine the notebook into a compact multi-seed workflow for the four reported configurations.

- **Student verification:** Compared all suggested changes against the original pipeline and assignment requirements. Verified the leakage-filtered split hash, preprocessing rules, model architectures, hyperparameter settings, metric definitions, and checkpoint-selection rule. Executed the full training, evaluation, and ablation workflow on Google Colab (Tesla T4), inspected all generated metrics, figures, and checkpoints, and verified checkpoint reload and `requirements.txt` reproduction.

- **Affected files/sections:** Assignment3/Assignment3.ipynb.

- **Responsible member:** Lê Nguyễn Gia Phúc.

## Model Architecture Review and Technical Verification

- **Tool:** Google Antigravity (Gemini).

- **Used by:** Lê Nguyễn Gia Phúc.

- **Development stage:** Model architecture verification and Methodology drafting (Milestone 1–2).

- **Task:** Review the CrisisMMD Humanitarian implementations and mathematical descriptions of the frozen ResNet-18 image encoder, frozen DistilBERT text encoder, `concat_fusion` head, and bidirectional multi-head `cross_attn_fusion` head ($d_c = 128$). Verify intermediate tensor dimensions, padding-mask handling, equation notation, and exact frozen and trainable parameter counts.

- **Prompt summary:** Provided the model implementations and draft Methodology descriptions. Asked to verify how 3 × 224 × 224 images and 64-token tweets map into pooled vectors ($\mathbb{R}^{512}$, $\mathbb{R}^{768}$) and unpooled sequences ($\mathbb{R}^{49 \times 512}$, $\mathbb{R}^{64 \times 768}$), check the Pre-LN bidirectional multi-head cross-attention equations and padding mask application, and verify the layer-by-layer parameter breakdowns across all four configurations.

- **AI contribution:** Verified the ResNet-18 and DistilBERT tensor shapes and parameter counts against TorchVision and Hugging Face Transformers implementations. Checked the linear projection dimensions, matrix transpose notation, dropout placement, and masked mean-pooling equations for `concat_fusion` (330,757 trainable parameters) and `cross_attn_fusion` (437,125 trainable parameters), and helped refine the architecture descriptions and parameter tables in Section 2.

- **Student verification:** Compared all explanations and equations against the actual PyTorch model code, official TorchVision and Transformers documentation, and runtime parameter counts printed by PyTorch before finalizing the Methodology section.

- **Affected files/sections:** Assignment3/Assignment3.ipynb, Report (Section 2: Methodology).

- **Responsible member:** Lê Nguyễn Gia Phúc.

## Feedback on Results Interpretation and Discussion

- **Tool:** Google Antigravity (Gemini).

- **Used by:** Nguyễn Việt Hùng, Hoàng Xuân Bách, Lê Nguyễn Gia Phúc.

- **Development stage:** Report writing and results analysis (Milestone 3).

- **Task:** Review the group’s initial interpretations of the CrisisMMD Humanitarian three-seed results and refine the structure, clarity, and evidence grounding of the discussion, error analysis, ablation study, and conclusions.

- **Prompt summary:** Provided the Assignment 3 discussion requirements, the completed three-seed experimental outputs (learning curves, overall and per-class tables, confusion matrices, qualitative galleries, unimodal agreement breakdown, and modality-shuffle ablation results), and draft interpretations. Requested feedback to organize the comparative discussion, error groups, and limitations strictly around measured evidence while avoiding unsupported claims or repetitive descriptions.

- **AI contribution:** Reviewed the draft text and suggested revisions to structure, phrasing, and analytical framing across Section 3. Helped connect overall and per-class gains, rare-class variance on `affected_individuals`, training overfitting behavior, the mutually exclusive five-group modality support/conflict table, the six error groups, the test-time modality-shuffle drops, and computational trade-offs to the assignment requirements, while clearly distinguishing measured findings from hypothesized causes and future work.

- **Student verification:** Compared all suggested revisions against the original drafts and assignment requirements. Cross-checked every numerical comparison and claim against the notebook outputs, result tables, learning curves, confusion matrices, and seed-42 qualitative examples.

- **Affected files/sections:** Report (Section 3: Implementation Results).

- **Responsible member:** Nguyễn Việt Hùng, Hoàng Xuân Bách, Lê Nguyễn Gia Phúc.

## English Language Editing

- **Tool:** Google Antigravity (Gemini).

- **Used by:** Hoàng Xuân Bách, Lê Nguyễn Gia Phúc, Nguyễn Việt Hùng.

- **Development stage:** Final Revision (Milestone 3).

- **Task:** Improve the grammar, clarity, conciseness, and readability of student-written explanations in the report, documentation, and presentation materials.

- **Prompt summary:** Provided draft paragraphs written by the group and requested sentence-level language editing: "Fix the grammar and improve the clarity of this paragraph without changing its meaning, technical terminology, or numerical results."

- **AI contribution:** Suggested corrections to grammar, sentence structure, word choice, and transitions across the report and presentation script. Proposed clearer wording for descriptions of the `image_only`, `text_only`, `concat_fusion`, and `cross_attn_fusion` results, error analysis, and ablation study while preserving the original interpretations and numerical values.

- **Student verification:** Compared all suggested edits against the original student-written paragraphs. Verified that model names, technical terminology, numerical values, units (% and STD), and comparisons remained consistent with the experimental outputs.

- **Affected files/sections:** Report, README.md, assignment3.html, and presentation slides.

- **Responsible member:** Hoàng Xuân Bách, Lê Nguyễn Gia Phúc, Nguyễn Việt Hùng.

## AI-Assisted Github Pages Skeleton

- **Tool:** GPT-5.6 Sol.

- **Development stage:** Planning (Milestone 1)

- **Used by:** Hoàng Xuân Bách, Lê Nguyễn Gia Phúc, Nguyễn Việt Hùng.

- **Task:** Create the initial HTML/CSS skeleton for the group website, including a landing page, assignment pages, and reusable table styles.

- **Prompt summary:** Requested a landing page layout and a basic HTML/CSS skeleton with placeholder sections, sample table markup, and shared styles for table headers, cells, and captions.

- **AI contribution:** The tool suggested the initial page structure and navigation layout. It also provided sample table markup and reusable CSS for consistent table formatting across the assignment pages.

- **Student verification:** Reviewed and revised the generated skeleton against the project requirements. Members added the course details, team profiles, and assignment descriptions. Also checked the semantic HTML structure, navigation links, table headers and captions, and how the layouts displayed at different screen sizes.

- **Affected files/sections:** index.html, style.css, assignment1.html, assignment2.html, assignment3.html.

- **Responsible members:** Hoàng Xuân Bách, Lê Nguyễn Gia Phúc, Nguyễn Việt Hùng.

## Consistency Verification Between Experimental Outputs and Report

- **Tool:** Google Antigravity (Gemini).

- **Used by:** Lê Nguyễn Gia Phúc.

- **Development stage:** Final Revision (Milestone 3).

- **Task:** Support the final consistency audit across the executed CrisisMMD Humanitarian notebook outputs, the compiled report (Sections 1–3), and the presentation slides.

- **Prompt summary:** Provided the final notebook outputs, compiled report PDF, and presentation slides. Requested assistance with checking numerical consistency, identifying outdated values, mismatched configuration settings, broken or overflowing LaTeX elements, and unsupported claims.

- **AI contribution:** Assisted with reviewing overall and per-class metric values, mean and STD calculations, parameter counts, computational costs, the five-group modality support/conflict table, and the test-time modality-shuffle ablation results. Verified that all tables, figures, captions, and conclusions matched the four reported configurations.

- **Student verification:** Compared all flagged items, numerical statements, tables, figures, and captions directly against the final notebook outputs and compiled PDF. Checked seed settings, model labels, units, and aggregation conventions, corrected all inconsistencies, and verified that conclusions stayed strictly supported by the experimental evidence.

- **Affected files/sections:** Report (Sections 1–3) and presentation slides.

- **Responsible member:** Lê Nguyễn Gia Phúc.

## Consistency Verification Between Experimental Outputs and GitHub Pages

- **Tool:** Google Antigravity (Gemini)

- **Development stage:** Final Revision (Milestone 3)

- **Used by:** Hoàng Xuân Bách.

- **Task:** Supporting the final consistency check between experimental outputs and the results presented on GitHub Pages.

- **Prompt summary:** Provided the final experimental outputs and the corresponding GitHub Pages content. Requested assistance with checking whether the published numerical summaries, tables, figures, and explanations accurately represented the completed experiments.

- **AI contribution:** Assisted with reviewing the consistency of displayed metrics, model names, variant labels, units, and figure descriptions. Suggested checking that published figures and summaries used the final results, with single-seed examples distinguished from results aggregated across three seeds.

- **Student verification:** Compared the Assignment 3 results displayed on GitHub Pages with the final notebook outputs. Checked numerical summaries, table entries, figure versions, captions, and model labels. Corrected outdated content and inspected the rendered pages to confirm that the updated results and figures were displayed correctly.

- **Affected files/sections:** assignment3.html

- **Responsible member:** Hoàng Xuân Bách.

## LaTeX Formatting Assistance

- **Tool:** Google Antigravity (Gemini)

- **Used by:** Lê Nguyễn Gia Phúc, Hoàng Xuân Bách, Nguyễn Việt Hùng

- **Development stage:** Report formatting and final revision (Milestone 3).

- **Task:** Improving the LaTeX presentation of student-provided report content.

- **Prompt summary:** Provided existing text, tables, and equations and requested formatting assistance. Requests included converting the experimental design into a comparison table, adjusting column widths and text alignment, splitting long tables, and formatting mathematical expressions without changing their intended meaning or numerical values.

- **AI contribution:** Suggested LaTeX environments and formatting code for tables, equations, and structured lists. Helped arrange the main comparison and ablation study side by side, merge shared experimental settings, and improve the readability of lengthy tables. Provided revised LaTeX snippets based on the supplied content.

- **Student verification:** Compiled the revised LaTeX and inspected the rendered report. Compared the formatted content with the original text and experimental outputs. Checked table entries, mathematical symbols, captions, labels, and cross-references, and adjusted spacing and page breaks where necessary.

- **Affected files/sections:** Report(LaTeX source code)

- **Responsible member:** Lê Nguyễn Gia Phúc, Hoàng Xuân Bách, Nguyễn Việt Hùng
