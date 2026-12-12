# -*- coding: utf-8 -*-
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from tenacity import before_log, retry_if_not_exception_type, wait_fixed, stop_after_attempt, after_log, retry

from videotrans.configure.config import logger, settings, params, TEMP_ROOT
from videotrans.configure.excepts import NO_RETRY_EXCEPT, StopTask
from videotrans.translator._base import BaseTrans


def get_cursor_api_key() -> str:
    return params.get('cursor_key') or os.environ.get('CURSOR_API_KEY', '')


@dataclass(repr=False)
class CursorTrans(BaseTrans):

    def __post_init__(self):
        super().__post_init__()
        self.ainame = 'cursor'
        self.model_name = self.model_name or params.get('cursor_model') or 'deepseek-v41-flash-1017'
        self.api_url = 'https://api.cursor.com'
        self.api_key = get_cursor_api_key()
        self._client = None
        # agent 运行在空目录且禁用全部工具，只做纯文本生成，避免读写项目文件
        self._cwd = f'{TEMP_ROOT}/cursor_agent_cwd'

    def _get_client(self):
        if self._client is None:
            from cursor_sdk import Client
            Path(self._cwd).mkdir(parents=True, exist_ok=True)
            self._client = Client.launch_bridge(workspace=self._cwd)
        return self._client

    def _unload(self):
        if self._client is not None:
            try:
                self._client.close()
            except Exception as e:
                logger.warning(f'[cursor] 关闭 SDK 客户端失败: {e}')
            self._client = None

    @retry(retry=retry_if_not_exception_type(NO_RETRY_EXCEPT), stop=(stop_after_attempt(settings.get('retry_nums'))), wait=wait_fixed(2), before=before_log(logger, logging.INFO), after=after_log(logger, logging.INFO))
    def _item_task(self, data: str, prev_text=None, next_text=None) -> str:
        if self._exit(): return
        if not self.api_key:
            raise StopTask('[cursor] CURSOR_API_KEY is not set, run `source env.sh` before starting')

        from cursor_sdk import Agent, AgentOptions, LocalAgentOptions, CursorAgentError
        options = AgentOptions(
            api_key=self.api_key,
            model=self.model_name,
            tools=[],
            local=LocalAgentOptions(cwd=self._cwd),
        )
        prompt = 'You are a top-tier Subtitle Translation Engine.\n\n' + self._get_prompt(data, prev_text, next_text)
        try:
            with Agent.create(options, client=self._get_client()) as agent:
                result = agent.send(prompt).wait()
        except CursorAgentError as e:
            if not getattr(e, 'is_retryable', False):
                raise StopTask(f'[cursor] {e}') from e
            raise

        if result.status != 'finished' or not result.result:
            raise RuntimeError(f'[cursor] run {result.status}: {result.id}')
        text = re.sub(r'<think>(.*?)</think>', '', result.result, flags=re.I | re.S)
        match = re.search(r'<TRANSLATED_TEXT>(.*?)</TRANSLATED_TEXT>', text, flags=re.S | re.I)
        if match:
            return match.group(1)
        return text.strip()
