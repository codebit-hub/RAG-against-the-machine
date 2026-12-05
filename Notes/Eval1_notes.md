c1r7s5% ./exams/scripts/exam_retrieval.sh \
--student-path ./student \
--moulinette-path ./moulinette-ubuntu
==============================================
RETRIEVAL EXAMINATION
==============================================
Student path: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/student
Moulinette path: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/moulinette-ubuntu
Eval directory: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/evaluations/retrieval/2026-12-02_14-08-51
Docs dataset: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/data/datasets/private/AnsweredQuestions/dataset_docs_private.json
Code dataset: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/data/datasets/private/AnsweredQuestions/dataset_code_private.json
==============================================

--- Test 1/4: Indexing (limit: 300s) ---
PASSED: Indexing completed in 17s (<= 300s)

--- Test 2/4: Warm Retrieval Throughput (200 questions in <= 90s) ---
  Running search_dataset on docs...
  Docs search: 54s
  Running search_dataset on code...
  Code search: 48s
FAILED: Warm retrieval took 102s > 90s

--- Test 3/4: Docs Recall@5 (threshold: 0.80) ---
  Evaluating: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/evaluations/retrieval/2026-12-02_14-08-51/search_results/dataset_docs_private.json
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.570 (57.0%)
📈 Recall@3: 0.730 (73.0%)
📈 Recall@5: 0.770 (77.0%)
📈 Recall@10: 0.830 (83.0%)
{'recall@1': 0.57, 'recall@3': 0.73, 'recall@5': 0.77, 'recall@10': 0.83}
FAIL: Recall@5 = 0.770 < 0.8
False
FAILED: Docs Recall@5 below threshold

--- Test 4/4: Code Recall@5 (threshold: 0.50) ---
  Evaluating: /sgoinfre/dporhomo/PROJECTS/ML04/RAG/evaluations/retrieval/2026-12-02_14-08-51/search_results/dataset_code_private.json
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.520 (52.0%)
📈 Recall@3: 0.740 (74.0%)
📈 Recall@5: 0.790 (79.0%)
📈 Recall@10: 0.860 (86.0%)
{'recall@1': 0.52, 'recall@3': 0.74, 'recall@5': 0.79, 'recall@10': 0.86}
PASS: Recall@5 = 0.790 >= 0.5
True
PASSED: Code Recall@5 meets threshold

--- Recall@5 Values (pass: Docs >= 80%, Code >= 50%) ---
  Docs Recall@5 = 0.770
  Code Recall@5 = 0.790

==============================================
FINAL RESULT: 2/4
==============================================



./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.560 (56.0%)
📈 Recall@3: 0.740 (74.0%)
📈 Recall@5: 0.790 (79.0%)
📈 Recall@10: 0.850 (85.0%)
{'recall@1': 0.56, 'recall@3': 0.74, 'recall@5': 0.79, 'recall@10': 0.85}
c1r7s5% ./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k=10 --max_context_length=2000
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.530 (53.0%)
📈 Recall@3: 0.770 (77.0%)
📈 Recall@5: 0.810 (81.0%)
📈 Recall@10: 0.850 (85.0%)
{'recall@1': 0.53, 'recall@3': 0.77, 'recall@5': 0.81, 'recall@10': 0.85}
c1r7s5% ./data/output/scripts/analyze_misses.py
zsh: permission denied: ./data/output/scripts/analyze_misses.py
c1r7s5% uv run python data/output/scripts/analyze_misses.py

[Miss #1 | Q2] What is the structure of a vLLM reranking API response?
  TRUTH : ['data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (22086-22492)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/entrypoints/openai/api_server.py (36201-37946)
  TOP 2 : data/raw/vllm-0.10.1/examples/online_serving/jinaai_rerank_client.py (0-1056)
  TOP 3 : data/raw/vllm-0.10.1/vllm/entrypoints/openai/serving_score.py (12602-14601)
  TOP 4 : data/raw/vllm-0.10.1/vllm/entrypoints/openai/run_batch.py (15561-17560)
  TOP 5 : data/raw/vllm-0.10.1/examples/online_serving/cohere_rerank_client.py (0-1401)

[Miss #2 | Q9] What CLI command is used for benchmarking latency in vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/cli/bench/latency.md (0-131)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/benchmark/latency.py (0-652)
  TOP 2 : data/raw/vllm-0.10.1/docs/cli/README.md (1758-2034)
  TOP 3 : data/raw/vllm-0.10.1/.buildkite/nightly-benchmarks/scripts/run-performance-benchmarks.sh (3531-5494)
  TOP 4 : data/raw/vllm-0.10.1/.buildkite/nightly-benchmarks/README.md (2857-4183)
  TOP 5 : data/raw/vllm-0.10.1/docs/contributing/profiling.md (3263-5200)

[Miss #3 | Q12] What is the CLI command to run batch processing in vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/cli/run-batch.md (0-123)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/run_batch.py (556-2402)
  TOP 2 : data/raw/vllm-0.10.1/docs/cli/README.md (0-246)
  TOP 3 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/openai.py (5266-7188)
  TOP 4 : data/raw/vllm-0.10.1/docs/cli/README.md (1758-2034)
  TOP 5 : data/raw/vllm-0.10.1/vllm/benchmarks/latency.py (2629-4628)

[Miss #4 | Q13] What are the main goals of vLLM V1's architecture redesign?
  TRUTH : ['data/raw/vllm-0.10.1/docs/usage/v1_guide.md (521-2132)']
  TOP 1 : data/raw/vllm-0.10.1/docs/features/disagg_prefill.md (0-1115)
  TOP 2 : data/raw/vllm-0.10.1/benchmarks/auto_tune/README.md (3373-4438)
  TOP 3 : data/raw/vllm-0.10.1/docs/design/arch_overview.md (1474-2156)
  TOP 4 : data/raw/vllm-0.10.1/docs/design/arch_overview.md (5081-7023)
  TOP 5 : data/raw/vllm-0.10.1/docs/design/arch_overview.md (4810-6138)

[Miss #5 | Q17] What hardware platform does vLLM support for running models besides GPUs?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/hardware_supported_models/tpu.md (0-5)']
  TOP 1 : data/raw/vllm-0.10.1/docs/features/quantization/fp8.md (0-1355)
  TOP 2 : data/raw/vllm-0.10.1/vllm/engine/arg_utils.py (75108-77107)
  TOP 3 : data/raw/vllm-0.10.1/vllm/engine/arg_utils.py (76908-78907)
  TOP 4 : data/raw/vllm-0.10.1/docs/README.md (1361-3250)
  TOP 5 : data/raw/vllm-0.10.1/docs/serving/parallelism_scaling.md (2951-4286)

[Miss #6 | Q22] Which quantization implementations in vLLM support AMD GPUs?
  TRUTH : ['data/raw/vllm-0.10.1/docs/features/quantization/supported_hardware.md (146-2057)']
  TOP 1 : data/raw/vllm-0.10.1/docs/features/quantization/fp8.md (0-1355)
  TOP 2 : data/raw/vllm-0.10.1/README.md (6827-8517)
  TOP 3 : data/raw/vllm-0.10.1/docs/README.md (1361-3250)
  TOP 4 : data/raw/vllm-0.10.1/examples/offline_inference/rlhf.py (0-1689)
  TOP 5 : data/raw/vllm-0.10.1/docs/serving/parallelism_scaling.md (2951-4286)

[Miss #7 | Q39] What are the system requirements for running vLLM on AWS Neuron?
  TRUTH : ['data/raw/vllm-0.10.1/docs/getting_started/installation/aws_neuron.md (596-2220)']
  TOP 1 : data/raw/vllm-0.10.1/docs/getting_started/installation/aws_neuron.md (2222-3556)
  TOP 2 : data/raw/vllm-0.10.1/docs/getting_started/installation/aws_neuron.md (0-595)
  TOP 3 : data/raw/vllm-0.10.1/docs/getting_started/installation/aws_neuron.md (5192-7191)
  TOP 4 : data/raw/vllm-0.10.1/.buildkite/scripts/hardware_ci/run-neuron-test.sh (0-1947)
  TOP 5 : data/raw/vllm-0.10.1/docs/getting_started/installation/aws_neuron.md (3910-5170)

[Miss #8 | Q41] What is the minimum version of flash-attn required for vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/supported_models.md (46599-47630)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/attention/utils/fa_utils.py (774-2756)
  TOP 2 : data/raw/vllm-0.10.1/vllm/v1/attention/backends/mla/common.py (30378-32377)
  TOP 3 : data/raw/vllm-0.10.1/vllm/attention/backends/mla/common.py (39742-41741)
  TOP 4 : data/raw/vllm-0.10.1/vllm/attention/backends/flash_attn.py (36450-38057)
  TOP 5 : data/raw/vllm-0.10.1/vllm/v1/attention/backends/flash_attn.py (17730-19729)

[Miss #9 | Q43] What is the CLI command to start vLLM serve?
  TRUTH : ['data/raw/vllm-0.10.1/docs/cli/serve.md (0-115)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/serve.py (1276-2708)
  TOP 2 : data/raw/vllm-0.10.1/docs/cli/README.md (0-246)
  TOP 3 : data/raw/vllm-0.10.1/docs/design/arch_overview.md (1474-2156)
  TOP 4 : data/raw/vllm-0.10.1/docs/cli/README.md (247-968)
  TOP 5 : data/raw/vllm-0.10.1/docs/cli/README.md (1758-2034)

[Miss #10 | Q48] What is the vLLM CLI command for benchmarking throughput?
  TRUTH : ['data/raw/vllm-0.10.1/docs/cli/bench/throughput.md (0-137)']
  TOP 1 : data/raw/vllm-0.10.1/docs/cli/README.md (1758-2034)
  TOP 2 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/benchmark/throughput.py (0-651)
  TOP 3 : data/raw/vllm-0.10.1/docs/mkdocs/hooks/generate_argparse.py (0-1100)
  TOP 4 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/__init__.py (0-481)
  TOP 5 : data/raw/vllm-0.10.1/docs/cli/README.md (2721-3052)

[Miss #11 | Q52] What Python client can be used to interact with vLLM's Embeddings API?
  TRUTH : ['data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (9383-9908)']
  TOP 1 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (9263-10779)
  TOP 2 : data/raw/vllm-0.10.1/examples/online_serving/openai_embedding_matryoshka_fy.py (0-991)
  TOP 3 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (8079-9262)
  TOP 4 : data/raw/vllm-0.10.1/docs/configuration/env_vars.md (0-907)
  TOP 5 : data/raw/vllm-0.10.1/examples/online_serving/openai_embedding_client.py (0-867)

[Miss #12 | Q57] What are the Python version requirements for vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (0-1989)']
  TOP 1 : data/raw/vllm-0.10.1/docs/getting_started/installation/gpu/cuda.inc.md (237-989)
  TOP 2 : data/raw/vllm-0.10.1/docs/getting_started/installation/cpu/s390x.inc.md (666-2451)
  TOP 3 : data/raw/vllm-0.10.1/CMakeLists.txt (0-1995)
  TOP 4 : data/raw/vllm-0.10.1/docs/contributing/README.md (1836-3674)
  TOP 5 : data/raw/vllm-0.10.1/pyproject.toml (0-1960)

[Miss #13 | Q60] What are the different levels of testing for models in vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/supported_models.md (53566-54656)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/config/__init__.py (140559-142558)
  TOP 2 : data/raw/vllm-0.10.1/vllm/entrypoints/llm.py (67898-69897)
  TOP 3 : data/raw/vllm-0.10.1/tests/v1/cudagraph/test_cudagraph_mode.py (3034-5033)
  TOP 4 : data/raw/vllm-0.10.1/tests/compile/test_basic_correctness.py (2712-4711)
  TOP 5 : data/raw/vllm-0.10.1/docs/contributing/model/tests.md (929-1774)

[Miss #14 | Q71] What error is raised when CMake executable cannot be found during vLLM build process?
  TRUTH : ['data/raw/vllm-0.10.1/setup.py (7446-7877)']
  TOP 1 : data/raw/vllm-0.10.1/docs/contributing/incremental_build.md (2182-3029)
  TOP 2 : data/raw/vllm-0.10.1/tools/generate_cmake_presets.py (2571-4570)
  TOP 3 : data/raw/vllm-0.10.1/CMakeLists.txt (0-1995)
  TOP 4 : data/raw/vllm-0.10.1/tools/generate_cmake_presets.py (771-2770)
  TOP 5 : data/raw/vllm-0.10.1/docs/contributing/incremental_build.md (4277-5468)

[Miss #15 | Q73] How do you pass image embeddings to vLLM's OpenAI server?
  TRUTH : ['data/raw/vllm-0.10.1/docs/features/multimodal_inputs.md (20511-22454)']
  TOP 1 : data/raw/vllm-0.10.1/examples/online_serving/openai_embedding_matryoshka_fy.py (0-991)
  TOP 2 : data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_client_for_multimodal.py (0-1869)
  TOP 3 : data/raw/vllm-0.10.1/examples/online_serving/openai_embedding_client.py (0-867)
  TOP 4 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (8079-9262)
  TOP 5 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (9383-11119)

[Miss #16 | Q85] Where can I find instructions for building vLLM Docker image from source?
  TRUTH : ['data/raw/vllm-0.10.1/docs/getting_started/installation/gpu/cuda.inc.md (13578-14000)']
  TOP 1 : data/raw/vllm-0.10.1/docs/deployment/docker.md (2328-3234)
  TOP 2 : data/raw/vllm-0.10.1/docs/getting_started/installation/gpu/rocm.inc.md (5386-5907)
  TOP 3 : data/raw/vllm-0.10.1/docs/deployment/docker.md (1644-2327)
  TOP 4 : data/raw/vllm-0.10.1/docs/deployment/docker.md (3235-4937)
  TOP 5 : data/raw/vllm-0.10.1/docs/getting_started/installation/aws_neuron.md (3557-3909)

[Miss #17 | Q88] What modalities does the Qwen2.5-Omni model support in vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/supported_models.md (40619-42485)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/model_executor/models/qwen2_5_omni_thinker.py (5045-6542)
  TOP 2 : data/raw/vllm-0.10.1/vllm/model_executor/models/qwen2_5_omni_thinker.py (27739-29738)
  TOP 3 : data/raw/vllm-0.10.1/examples/offline_inference/qwen2_5_omni/README.md (0-1141)
  TOP 4 : data/raw/vllm-0.10.1/vllm/model_executor/models/qwen2_5_omni_thinker.py (0-1999)
  TOP 5 : data/raw/vllm-0.10.1/vllm/model_executor/models/qwen2_5_omni_thinker.py (15714-17713)

[Miss #18 | Q89] Why does vLLM cache multi-modal outputs from HuggingFace processors?
  TRUTH : ['data/raw/vllm-0.10.1/docs/design/mm_processing.md (3769-4808)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/entrypoints/llm.py (6698-8697)
  TOP 2 : data/raw/vllm-0.10.1/vllm/model_executor/models/idefics3.py (0-1999)
  TOP 3 : data/raw/vllm-0.10.1/vllm/model_executor/models/qwen2_audio.py (0-1999)
  TOP 4 : data/raw/vllm-0.10.1/vllm/multimodal/inputs.py (0-1999)
  TOP 5 : data/raw/vllm-0.10.1/docs/design/huggingface_integration.md (0-1817)

[Miss #19 | Q93] What is the CLI command for starting a chat interface in vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/docs/cli/chat.md (0-55)']
  TOP 1 : data/raw/vllm-0.10.1/docs/cli/README.md (0-246)
  TOP 2 : data/raw/vllm-0.10.1/docs/design/arch_overview.md (1474-2156)
  TOP 3 : data/raw/vllm-0.10.1/examples/online_serving/streamlit_openai_chatbot_webserver.py (0-1771)
  TOP 4 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/openai.py (2746-4745)
  TOP 5 : data/raw/vllm-0.10.1/vllm/entrypoints/cli/openai.py (5266-7188)

[Miss #20 | Q98] What is the anchor link for the chat template section in vLLM's OpenAI compatible server documentation?
  TRUTH : ['data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (3936-3958)']
  TOP 1 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (3960-5898)
  TOP 2 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (5426-6214)
  TOP 3 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (6215-6762)
  TOP 4 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (9263-10779)
  TOP 5 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (9383-11119)

[Miss #21 | Q99] Which vLLM features are not supported on TPU hardware?
  TRUTH : ['data/raw/vllm-0.10.1/docs/features/compatibility_matrix.md (2588-4489)']
  TOP 1 : data/raw/vllm-0.10.1/docs/configuration/tpu.md (5142-6438)
  TOP 2 : data/raw/vllm-0.10.1/docs/features/quantization/supported_hardware.md (2057-2697)
  TOP 3 : data/raw/vllm-0.10.1/docs/features/quantization/supported_hardware.md (0-218)
  TOP 4 : data/raw/vllm-0.10.1/docs/features/quantization/supported_hardware.md (144-2056)
  TOP 5 : data/raw/vllm-0.10.1/docs/features/quantization/bitblas.md (0-967)

Total misses at Recall@5: 21 / 100

