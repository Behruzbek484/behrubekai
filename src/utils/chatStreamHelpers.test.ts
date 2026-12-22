import test from 'node:test';
import assert from 'node:assert/strict';

import {
  initExecutionTrace,
  reduceSseStreamEvent,
} from './chatStreamHelpers';
import type { ChatMessage } from '../types/studio';

function makeAssistantDraft(overrides?: Partial<ChatMessage>): ChatMessage {
  return {
    id: 'asst-1',
    role: 'assistant',
    content: '',
    isStreaming: true,
    statusStage: 'reading',
    statusMode: 'standard',
    statusDetail: "So'rov tayyorlanmoqda...",
    statusHistory: [
      {
        stage: 'reading',
        mode: 'standard',
        detail: "So'rov tayyorlanmoqda...",
        status: 'running',
      },
    ],
    executionTrace: initExecutionTrace(),
    ...overrides,
  };
}

test('_seq deduplication ignores replayed or out-of-order SSE frames', () => {
  let msg = makeAssistantDraft();

  const r1 = reduceSseStreamEvent(msg, { _seq: 1, type: 'token', text: 'Salom' });
  assert.equal(r1.duplicate, false);
  msg = r1.message;
  assert.equal(msg.content, 'Salom');
  assert.equal(msg.lastSseSeq, 1);

  const dup = reduceSseStreamEvent(msg, { _seq: 1, type: 'token', text: 'Salom' });
  assert.equal(dup.duplicate, true);
  assert.equal(dup.message.content, 'Salom');

  const older = reduceSseStreamEvent(msg, {
    _seq: 0,
    type: 'agent_stage_started',
    stage_id: 'reading',
    stage: 'reading',
  });
  assert.equal(older.duplicate, true);
  assert.equal(older.message.executionTrace?.stages.length, 0);
});

test('<think> chunks keep Fikrlash jarayoni detail and switch to Javob yozilmoqda after </think>', () => {
  let msg = makeAssistantDraft({ statusMode: 'think' });

  msg = reduceSseStreamEvent(
    msg,
    { _seq: 1, type: 'token', text: '<think>Birinchi tahlil' },
    { chatMode: 'think' },
  ).message;
  assert.equal(msg.statusStage, 'generating');
  assert.equal(msg.statusDetail, 'Fikrlash jarayoni...');

  msg = reduceSseStreamEvent(
    msg,
    { _seq: 2, type: 'token', text: ' davom etmoqda</think>' },
    { chatMode: 'think' },
  ).message;
  assert.equal(msg.statusDetail, 'Fikrlash jarayoni...');

  msg = reduceSseStreamEvent(
    msg,
    { _seq: 3, type: 'token', text: 'Mana javob:' },
    { chatMode: 'think' },
  ).message;
  assert.equal(msg.statusStage, 'generating');
  assert.equal(msg.statusDetail, 'Javob yozilmoqda...');
});

test('workspace_status never fabricates Editing ui_status', () => {
  const msg = makeAssistantDraft();
  const res = reduceSseStreamEvent(msg, {
    _seq: 1,
    type: 'workspace_status',
    stage: 'editing',
  });
  assert.equal(res.duplicate, false);
  assert.equal(res.message.agentSteps?.length, 1);
  assert.equal(res.message.agentSteps?.[0].ui_status, 'Reading');
  assert.equal(res.message.agentSteps?.[0].ui_label, 'Reading');
  assert.notEqual(res.message.statusStage, 'editing');
});

test('all 12 agent_* execution trace events populate executionTrace cleanly', () => {
  let msg = makeAssistantDraft();
  let seq = 1;

  const push = (ev: Record<string, unknown>) => {
    const res = reduceSseStreamEvent(msg, { _seq: seq++, ...ev }, { chatMode: 'standard' });
    msg = res.message;
    return res;
  };

  push({
    type: 'agent_stage_started',
    trace_id: 'tr-123',
    stage_id: 'reading',
    stage: 'reading',
    label: 'Routing',
    detail: 'Tekshirilmoqda',
    trigger_source: 'simple_chat',
    started_at_ms: 1000,
  });
  assert.equal(msg.executionTrace?.traceId, 'tr-123');
  assert.equal(msg.executionTrace?.routeTriggerSource, 'simple_chat');
  assert.equal(msg.executionTrace?.stages[0].status, 'running');

  push({
    type: 'agent_stage_completed',
    stage_id: 'reading',
    stage: 'reading',
    duration_ms: 18,
    detail: 'Tayyor',
  });
  assert.equal(msg.executionTrace?.stages[0].status, 'done');
  assert.equal(msg.executionTrace?.stages[0].durationMs, 18);

  push({
    type: 'agent_retrieval_started',
    source: 'tech_rag',
    query: 'sqlite fts5',
    skipped: false,
  });
  push({
    type: 'agent_retrieval_completed',
    source: 'tech_rag',
    skipped: false,
    hits_count: 3,
    duration_ms: 24,
    top_titles: ['SQLite FTS5 Guide'],
  });
  push({
    type: 'agent_retrieval_completed',
    source: 'web_search',
    skipped: true,
    skip_reason: 'disabled',
  });
  assert.equal(msg.executionTrace?.retrievals.length, 2);
  assert.equal(msg.executionTrace?.retrievals[0].hitsCount, 3);
  assert.equal(msg.executionTrace?.retrievals[1].status, 'skipped');
  assert.equal(msg.executionTrace?.retrievals[1].skipReason, 'disabled');

  push({
    type: 'agent_tool_call',
    call_id: 'call-1',
    step: 1,
    tool: 'read_project_file',
    args_preview: 'backend/app.py',
    scope: 'host_repo',
    trigger_source: 'react_loop',
  });
  push({
    type: 'agent_permission_required',
    approval_id: 'apr-99',
    scope: 'host_repo',
    tool: 'host_repo_read',
    reason: 'Loyiha faylini oqish',
    ts_ms: 1040,
  });
  push({
    type: 'agent_tool_result',
    call_id: 'call-1',
    step: 1,
    tool: 'read_project_file',
    ok: true,
    duration_ms: 11,
    output_preview: 'def main(): ...',
    mutated_paths: [],
  });
  assert.equal(msg.executionTrace?.toolCalls.length, 1);
  assert.equal(msg.executionTrace?.toolCalls[0].status, 'done');
  assert.equal(msg.executionTrace?.toolCalls[0].durationMs, 11);
  assert.equal(msg.executionTrace?.permissions.length, 1);
  assert.equal(msg.executionTrace?.permissions[0].approvalId, 'apr-99');

  push({
    type: 'agent_llm_started',
    model: 'Qwen3.5-2B',
    route_mode: 'rag_chat',
    knowledge_lane: 'tech_official',
    prompt_tokens: 1420,
    budget_total: 4096,
    budget_used: 1850,
    dropped_sections: ['web_context'],
    section_tokens: { system: 400, rag: 1020 },
  });
  assert.equal(msg.executionTrace?.llm?.status, 'running');
  assert.equal(msg.executionTrace?.llm?.promptTokens, 1420);
  assert.deepEqual(msg.executionTrace?.llm?.droppedSections, ['web_context']);

  push({
    type: 'agent_llm_completed',
    finish_reason: 'stop',
    ttft_ms: 95,
    duration_ms: 610,
    output_chars: 320,
  });
  assert.equal(msg.executionTrace?.llm?.status, 'done');
  assert.equal(msg.executionTrace?.llm?.ttftMs, 95);

  push({
    type: 'agent_stage_started',
    stage_id: 'postcheck',
    stage: 'postcheck',
  });
  push({
    type: 'agent_stage_failed',
    stage_id: 'postcheck',
    stage: 'postcheck',
    duration_ms: 7,
    error_message: 'Minor syntax warning',
  });
  const errRes = push({
    type: 'agent_error',
    stage: 'postcheck',
    error_message: 'Traceback (most recent call last):\n  File "app.py", line 1\nValueError: Minor syntax warning',
    recoverable: true,
    ts_ms: 1700,
  });
  assert.ok(errRes.errorText?.includes('Minor syntax warning'));
  assert.ok(!errRes.errorText?.includes('Traceback'));
  assert.equal(msg.executionTrace?.stages[1].status, 'error');
  assert.equal(msg.executionTrace?.errors.length, 1);
  assert.equal(msg.statusStage, 'error');

  push({
    type: 'agent_finished',
    route_mode: 'rag_chat',
    knowledge_lane: 'tech_official',
    total_duration_ms: 712,
    finish_reason: 'stop',
    mutated_paths: ['src/App.tsx'],
    retrieval_summary: {
      rag_hits: 3,
      web_hits: 0,
      chat_history_hits: 1,
      project_memory_hits: 0,
    },
  });
  assert.equal(msg.executionTrace?.totalDurationMs, 712);
  assert.deepEqual(msg.executionTrace?.mutatedPaths, ['src/App.tsx']);
  assert.equal(msg.executionTrace?.retrievalSummary?.ragHits, 3);
  assert.equal(msg.executionTrace?.retrievalSummary?.chatHistoryHits, 1);
});

test('error and done terminal SSE events finalize streaming state cleanly', () => {
  const errMsg = makeAssistantDraft();
  const errRes = reduceSseStreamEvent(errMsg, {
    _seq: 5,
    type: 'error',
    text: 'Model band',
  });
  assert.equal(errRes.streamDone, true);
  assert.equal(errRes.errorText, 'Model band');
  assert.equal(errRes.message.isStreaming, false);
  assert.equal(errRes.message.statusStage, 'error');

  const okMsg = makeAssistantDraft({ statusStage: 'generating' });
  const doneRes = reduceSseStreamEvent(okMsg, {
    _seq: 6,
    type: 'done',
    finish_reason: 'stop',
    assistant_db_id: 42,
  });
  assert.equal(doneRes.streamDone, true);
  assert.equal(doneRes.message.isStreaming, false);
  assert.equal(doneRes.message.statusStage, 'done');
  assert.equal(doneRes.message.dbId, 42);
  assert.equal(doneRes.message.finishReason, 'stop');
});
