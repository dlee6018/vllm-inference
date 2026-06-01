import asyncio
import json
import logging
import os
import threading
import time
import uuid

import numpy as np
import triton_python_backend_utils as pb_utils
from vllm import AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "300"))


class TritonPythonModel:
    def initialize(self, args):
        try:
            self.model_config = json.loads(args["model_config"])

            model_id = os.environ.get("MODEL_ID", "google/gemma-3-12b-it")
            gpu_memory_utilization = float(os.environ.get("GPU_MEMORY_UTIL", "0.85"))
            max_model_len = int(os.environ.get("MAX_MODEL_LEN", "8192"))
            max_num_seqs = int(os.environ.get("MAX_NUM_SEQS", "256"))

            # Chunked prefill — read by experiment_matrix configs
            _chunked_str = os.environ.get("VLLM_ENABLE_CHUNKED_PREFILL", "false").lower()
            enable_chunked_prefill = _chunked_str in ("1", "true", "yes")
            max_num_batched_tokens = None
            if enable_chunked_prefill:
                _mbt = os.environ.get("VLLM_MAX_NUM_BATCHED_TOKENS")
                if _mbt:
                    max_num_batched_tokens = int(_mbt)

            _prefix_str = os.environ.get("VLLM_ENABLE_PREFIX_CACHING", "false").lower()
            enable_prefix_caching = _prefix_str in ("1", "true", "yes")

            logger.info(
                "Initializing vLLM engine: model_id=%s gpu_memory_utilization=%s "
                "max_model_len=%s max_num_seqs=%s chunked_prefill=%s "
                "max_num_batched_tokens=%s prefix_caching=%s request_timeout_s=%s",
                model_id,
                gpu_memory_utilization,
                max_model_len,
                max_num_seqs,
                enable_chunked_prefill,
                max_num_batched_tokens,
                enable_prefix_caching,
                REQUEST_TIMEOUT_S,
            )

            engine_args = AsyncEngineArgs(
                model=model_id,
                tokenizer=model_id,
                dtype="float16",
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                enforce_eager=False,
                disable_log_requests=False,
                max_num_seqs=max_num_seqs,
                enable_chunked_prefill=enable_chunked_prefill,
                max_num_batched_tokens=max_num_batched_tokens,
                enable_prefix_caching=enable_prefix_caching,
            )

            self.engine = AsyncLLMEngine.from_engine_args(engine_args)

            self.loop = asyncio.new_event_loop()
            self._loop_thread = threading.Thread(
                target=self.loop.run_forever, daemon=True
            )
            self._loop_thread.start()

            logger.info("vLLM engine initialized successfully: model_id=%s", model_id)
        except Exception as e:
            logger.error(
                "Model initialization failed: %s", e, exc_info=True
            )
            raise pb_utils.TritonModelException(
                f"Model initialization failed: {e}"
            ) from e

    def execute(self, requests):
        for request in requests:
            response_sender = request.get_response_sender()
            try:
                # Extract text_input
                text_input_tensor = pb_utils.get_input_tensor_by_name(
                    request, "text_input"
                )
                prompt = text_input_tensor.as_numpy()[0]
                if isinstance(prompt, bytes):
                    prompt = prompt.decode("utf-8")

                # Extract stream flag (default True)
                stream_tensor = pb_utils.get_input_tensor_by_name(request, "stream")
                if stream_tensor is not None:
                    stream = bool(stream_tensor.as_numpy()[0])
                else:
                    stream = True

                # Extract sampling_parameters JSON string (default "{}")
                sampling_params_tensor = pb_utils.get_input_tensor_by_name(
                    request, "sampling_parameters"
                )
                if sampling_params_tensor is not None:
                    sampling_params_str = sampling_params_tensor.as_numpy()[0]
                    if isinstance(sampling_params_str, bytes):
                        sampling_params_str = sampling_params_str.decode("utf-8")
                else:
                    sampling_params_str = "{}"

                sampling_params_dict = json.loads(sampling_params_str)

                # vLLM ≥0.6.3: top_k=0 is invalid; use -1 to disable top-k.
                # Accept legacy 0 from callers and silently convert.
                top_k = sampling_params_dict.get("top_k", -1)
                if top_k == 0:
                    top_k = -1

                sampling_params = SamplingParams(
                    temperature=sampling_params_dict.get("temperature", 1.0),
                    top_p=sampling_params_dict.get("top_p", 1.0),
                    max_tokens=sampling_params_dict.get("max_tokens", 512),
                    top_k=top_k,
                    frequency_penalty=sampling_params_dict.get(
                        "frequency_penalty", 0.0
                    ),
                    presence_penalty=sampling_params_dict.get(
                        "presence_penalty", 0.0
                    ),
                    stop=sampling_params_dict.get("stop", None),
                )

                request_id = str(uuid.uuid4())

                if stream:
                    asyncio.run_coroutine_threadsafe(
                        self._stream_response(
                            request_id, prompt, sampling_params, response_sender
                        ),
                        self.loop,
                    )
                else:
                    asyncio.run_coroutine_threadsafe(
                        self._collect_response(
                            request_id, prompt, sampling_params, response_sender
                        ),
                        self.loop,
                    )

            except Exception as e:
                logger.error(
                    "execute() failed to schedule request: %s", e, exc_info=True
                )
                error_response = pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(str(e)),
                )
                response_sender.send(
                    error_response,
                    flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
                )

        return None

    async def _stream_response(
        self, request_id, prompt, sampling_params, response_sender
    ):
        start_time = time.monotonic()
        final_finish_reason = None
        final_token_count = 0
        sent_final = False
        try:
            async def _generate_with_timeout():
                async for output in self.engine.generate(
                    prompt, sampling_params, request_id
                ):
                    yield output

            async def _run():
                nonlocal final_finish_reason, final_token_count, sent_final
                async for output in _generate_with_timeout():
                    text_outputs = [output.outputs[0].text]
                    out_tensor = pb_utils.Tensor(
                        "text_output", np.array(text_outputs, dtype=object)
                    )
                    response = pb_utils.InferenceResponse(
                        output_tensors=[out_tensor]
                    )
                    flags = (
                        pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
                        if output.finished
                        else 0
                    )
                    response_sender.send(response, flags=flags)
                    if output.finished:
                        sent_final = True
                        final_finish_reason = output.outputs[0].finish_reason
                        final_token_count = len(output.outputs[0].token_ids)

            try:
                await asyncio.wait_for(_run(), timeout=REQUEST_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.error(
                    "Request timed out: request_id=%s timeout_s=%s",
                    request_id,
                    REQUEST_TIMEOUT_S,
                )
                try:
                    await self.engine.abort(request_id)
                except Exception as abort_err:
                    logger.warning(
                        "Failed to abort timed-out request request_id=%s: %s",
                        request_id,
                        abort_err,
                    )
                if not sent_final:
                    error_response = pb_utils.InferenceResponse(
                        output_tensors=[],
                        error=pb_utils.TritonError(
                            f"Request {request_id} timed out after {REQUEST_TIMEOUT_S}s"
                        ),
                    )
                    response_sender.send(
                        error_response,
                        flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
                    )
                    sent_final = True
                return

        except Exception as e:
            logger.error(
                "Error during streaming for request_id=%s: %s",
                request_id,
                e,
                exc_info=True,
            )
            if not sent_final:
                error_response = pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(
                        f"Streaming error for request {request_id}: {e}"
                    ),
                )
                response_sender.send(
                    error_response,
                    flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
                )
                sent_final = True
        finally:
            elapsed = time.monotonic() - start_time
            logger.debug(
                "Stream request complete: request_id=%s tokens=%s "
                "finish_reason=%s elapsed_s=%.3f",
                request_id,
                final_token_count,
                final_finish_reason,
                elapsed,
            )

    async def _collect_response(
        self, request_id, prompt, sampling_params, response_sender
    ):
        start_time = time.monotonic()
        sent_final = False
        try:
            final_output = None

            async def _run():
                nonlocal final_output
                async for output in self.engine.generate(
                    prompt, sampling_params, request_id
                ):
                    final_output = output

            try:
                await asyncio.wait_for(_run(), timeout=REQUEST_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.error(
                    "Request timed out: request_id=%s timeout_s=%s",
                    request_id,
                    REQUEST_TIMEOUT_S,
                )
                try:
                    await self.engine.abort(request_id)
                except Exception as abort_err:
                    logger.warning(
                        "Failed to abort timed-out request request_id=%s: %s",
                        request_id,
                        abort_err,
                    )
                error_response = pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(
                        f"Request {request_id} timed out after {REQUEST_TIMEOUT_S}s"
                    ),
                )
                response_sender.send(
                    error_response,
                    flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
                )
                sent_final = True
                return

            if final_output is not None:
                text_outputs = [final_output.outputs[0].text]
                finish_reason = final_output.outputs[0].finish_reason
                token_count = len(final_output.outputs[0].token_ids)
            else:
                text_outputs = [""]
                finish_reason = None
                token_count = 0

            out_tensor = pb_utils.Tensor(
                "text_output", np.array(text_outputs, dtype=object)
            )
            response = pb_utils.InferenceResponse(output_tensors=[out_tensor])
            response_sender.send(
                response, flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
            )
            sent_final = True

            elapsed = time.monotonic() - start_time
            logger.debug(
                "Collect request complete: request_id=%s tokens=%s "
                "finish_reason=%s elapsed_s=%.3f",
                request_id,
                token_count,
                finish_reason,
                elapsed,
            )

        except Exception as e:
            logger.error(
                "Error during collection for request_id=%s: %s",
                request_id,
                e,
                exc_info=True,
            )
            if not sent_final:
                error_response = pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(
                        f"Collection error for request {request_id}: {e}"
                    ),
                )
                response_sender.send(
                    error_response,
                    flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL,
                )

    def finalize(self):
        logger.info("Finalizing vLLM Triton model, shutting down engine and event loop")
        try:
            if hasattr(self, "engine"):
                try:
                    asyncio.run_coroutine_threadsafe(
                        self.engine.shutdown(), self.loop
                    ).result(timeout=30)
                except Exception as e:
                    logger.warning("Engine shutdown raised: %s", e)
        finally:
            if hasattr(self, "loop") and self.loop.is_running():
                self.loop.call_soon_threadsafe(self.loop.stop)
            if hasattr(self, "_loop_thread"):
                self._loop_thread.join(timeout=10)
            logger.info("vLLM Triton model finalized")
