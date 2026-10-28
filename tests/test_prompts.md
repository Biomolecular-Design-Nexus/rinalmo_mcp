# RiNALMo MCP Integration Test Prompts

## Tool Discovery Tests

### Test 1: List All Tools
**Prompt:** "What RiNALMo tools are available? Give me a brief description of each tool."

**Expected Response:** Should list all 12 tools with descriptions:
- Job management tools (5): get_job_status, get_job_result, get_job_log, cancel_job, list_jobs
- Synchronous tools (3): extract_rna_embeddings, predict_secondary_structure, classify_rna_sequences
- Submit tools (4): submit_rna_embeddings, submit_secondary_structure, submit_rna_classification, submit_batch_rna_analysis

### Test 2: Tool Details
**Prompt:** "Explain how to use the extract_rna_embeddings tool, including all parameters."

**Expected Response:** Should show detailed parameters and usage example.

## Synchronous Tool Tests

### Test 3: RNA Embeddings Extraction (Mock Mode)
**Prompt:** "Use extract_rna_embeddings with input_file='examples/data/demo_sequences.fasta' and use_mock=true"

**Expected Response:** Should complete within 30 seconds and return:
```json
{
  "status": "success",
  "embeddings_shape": [N, padded_length, 1280],
  "num_sequences": X,
  "processing_time": Y.Z
}
```

### Test 4: Secondary Structure Prediction (Mock Mode)
**Prompt:** "Run predict_secondary_structure on examples/data/demo_sequences.fasta with use_mock=true and threshold=0.6"

**Expected Response:** Should complete quickly and return structure predictions.

### Test 5: RNA Classification (Mock Mode)
**Prompt:** "Classify RNA sequences using classify_rna_sequences with task='ncrna', input_file='examples/data/demo_sequences.fasta', and use_mock=true"

**Expected Response:** Should return classification results with predictions and probabilities.

### Test 6: Error Handling
**Prompt:** "Try running extract_rna_embeddings with input_file='/nonexistent/file.fasta'"

**Expected Response:** Should return structured error message:
```json
{
  "status": "error",
  "error": "File not found: /nonexistent/file.fasta"
}
```

## Submit API Tests

### Test 7: Submit RNA Embeddings Job
**Prompt:** "Submit a long-running RNA embeddings extraction job using submit_rna_embeddings with input_file='examples/data/demo_sequences.fasta'"

**Expected Response:**
```json
{
  "status": "submitted",
  "job_id": "rna_embeddings_demo_sequences.fasta_XXXXXX",
  "message": "Job submitted successfully"
}
```

### Test 8: Check Job Status
**Prompt:** "Check the status of job [job_id_from_test_7]"

**Expected Response:** Should show job status (pending/running/completed).

### Test 9: Get Job Results
**Prompt:** "Get the results for job [job_id_from_test_7] (wait until completed)"

**Expected Response:** Should return job results once completed.

### Test 10: View Job Logs
**Prompt:** "Show me the last 20 lines of logs for job [job_id_from_test_7]"

**Expected Response:** Should show execution logs.

### Test 11: List All Jobs
**Prompt:** "List all submitted jobs and their current status"

**Expected Response:** Should list all jobs with metadata.

### Test 12: Cancel Job (if running)
**Prompt:** "Cancel job [job_id] if it's still running"

**Expected Response:** Should cancel or indicate job is already completed.

## Batch Processing Tests

### Test 13: Submit Batch Analysis
**Prompt:** "Process multiple RNA files in batch using submit_batch_rna_analysis with input_files=['examples/data/demo_sequences.fasta'] and analysis_type='all'"

**Expected Response:** Should submit batch job for comprehensive analysis.

### Test 14: Batch Job Status and Results
**Prompt:** "Check status and get results for batch job [batch_job_id]"

**Expected Response:** Should show batch processing status and results.

## Real-World End-to-End Scenarios

### Test 15: Full RNA Analysis Pipeline
**Prompt:** "I have RNA sequences in examples/data/demo_sequences.fasta. Please:
1. First extract embeddings using mock mode for speed
2. Then predict secondary structures
3. Finally classify the sequences for ncRNA detection
4. Summarize all results"

**Expected Workflow:**
- Execute extract_rna_embeddings with mock=true
- Execute predict_secondary_structure with mock=true
- Execute classify_rna_sequences with task='ncrna' and mock=true
- Provide summary of findings

### Test 16: Conditional Processing
**Prompt:** "Check the number of sequences in examples/data/demo_sequences.fasta. If it has more than 10 sequences, submit a batch analysis job. Otherwise, process directly with sync tools."

**Expected Behavior:** Should analyze file and choose appropriate processing method.

### Test 17: Error Recovery Workflow
**Prompt:** "Submit a secondary structure prediction job for examples/data/demo_sequences.fasta. If it fails, show me the error log and suggest what might be wrong."

**Expected Workflow:**
- Submit job using submit_secondary_structure
- Monitor job status
- If failed, retrieve logs with get_job_log
- Analyze and suggest fixes

### Test 18: Iterative Analysis
**Prompt:** "Process examples/data/demo_sequences.fasta step by step:
1. Start with embeddings extraction (sync)
2. Use those results to predict structure (sync)
3. Submit classification job in background while we review structure results"

**Expected Workflow:** Coordinated use of sync and async tools.

### Test 19: Job Management Scenario
**Prompt:** "Submit 3 different analysis jobs for examples/data/demo_sequences.fasta (embeddings, structure, classification), then show me a status dashboard of all running jobs and their progress."

**Expected Workflow:**
- Submit 3 jobs using submit_* functions
- Use list_jobs to show status dashboard
- Periodically check status with get_job_status

### Test 20: Resource Management
**Prompt:** "Submit a batch analysis job, monitor its resource usage, and if it runs too long (>5 minutes in real scenario), cancel it and switch to sync processing."

**Expected Workflow:**
- Submit batch job
- Monitor with get_job_status
- Conditional cancel with cancel_job
- Fallback to sync tools

## Validation Checklist

For each test, verify:
- [ ] Response time appropriate (sync: <30s, submit: immediate)
- [ ] Structured JSON response format
- [ ] Proper error handling with helpful messages
- [ ] Job IDs are valid and trackable
- [ ] File paths resolve correctly (both relative and absolute)
- [ ] Mock mode works for testing
- [ ] Real processing mode available (when needed)
- [ ] Logs are accessible and informative
- [ ] Cleanup/cancellation works properly

## Performance Benchmarks

### Sync Tool Targets:
- extract_rna_embeddings (mock): <5 seconds for 10 sequences
- predict_secondary_structure (mock): <5 seconds for 10 sequences
- classify_rna_sequences (mock): <5 seconds for 10 sequences

### Submit API Targets:
- Job submission: <2 seconds
- Status check: <1 second
- Result retrieval: <3 seconds
- Log retrieval: <2 seconds

### Error Recovery:
- Invalid file paths: Immediate error response
- Malformed parameters: Clear validation errors
- Job failures: Detailed error logs available
