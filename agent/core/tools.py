import re
import json
from typing import Any
from agent.core.AgentState import AgentState, TaskItem, TaskStatus

def extract_json_data(text: str) -> None | dict:
    """ 尝试从模型输出中提取 JSON 对象 """
    text = text.strip()

    code_block_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if code_block_match:
        return code_block_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        text = text[start:end + 1].strip()

    if not text:
        return None
    try:
        data = json.loads(text)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    return data

def mark_task_done(state: AgentState, task: TaskItem) -> None:
    """ 将任务标记为完成 """
    task.status = TaskStatus.DONE
    if task.task_id not in state.completed_task_ids:
        state.completed_task_ids.append(task.task_id)

    if task.task_id in state.failed_task_ids:
        state.failed_task_ids.remove(task.task_id)

    state.need_retry = False
    state.error_message = None

def mark_task_failed(state: AgentState, task: TaskItem, error_message: str) -> None:
    """ 将任务标记为失败，并把错误写回状态 """
    task.status = TaskStatus.FAILED
    if task.task_id not in state.failed_task_ids:
        state.failed_task_ids.append(task.task_id)

    state.need_retry = True
    state.error_message = error_message

def clean_text(text: Any) -> str:
    """ 清洗文本 """
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text
