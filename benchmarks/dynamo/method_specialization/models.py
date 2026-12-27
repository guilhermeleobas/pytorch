"""Worker: tracing time of one Hugging Face model. The configs are small and
the weights random, so nothing is downloaded: tracing time depends on the
number of layers and not on their width.

    python models.py OUT.json MODEL CPU
"""

import json
import sys
import time
import warnings

import clock

import torch


warnings.filterwarnings("ignore")

REPS = 7
NAMES = ("GPT-2", "BERT", "Llama", "Qwen2", "T5")


def make(name: str):
    import transformers as t

    small = {
        "vocab_size": 1000,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
    }
    config = {
        "GPT-2": lambda: t.GPT2Config(vocab_size=1000, n_embd=64, n_layer=6, n_head=4),
        "BERT": lambda: t.BertConfig(**small),
        "Llama": lambda: t.LlamaConfig(**small, num_key_value_heads=2),
        "Qwen2": lambda: t.Qwen2Config(**small, num_key_value_heads=2),
        "T5": lambda: t.T5Config(
            vocab_size=1000, d_model=64, d_kv=16, d_ff=128, num_layers=6, num_heads=4
        ),
    }[name]()
    torch.manual_seed(0)
    model = t.AutoModel.from_config(config).eval()
    ids = torch.randint(0, 1000, (2, 16))
    kwargs = {"input_ids": ids}
    if config.is_encoder_decoder:
        kwargs["decoder_input_ids"] = ids[:, :8]
    return model, kwargs


class TracingClock:
    """Time in InstructionTranslator.run without compile_subgraph: symbolic
    execution only, no graph compile, codegen or guard build."""

    def __init__(self) -> None:
        from torch._dynamo.output_graph import OutputGraph
        from torch._dynamo.symbolic_convert import InstructionTranslator

        self.seconds = 0.0
        self._wrap(InstructionTranslator, "run", 1)
        self._wrap(OutputGraph, "compile_subgraph", -1)

    def _wrap(self, cls: type, name: str, sign: int) -> None:
        orig = getattr(cls, name)

        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                self.seconds += sign * (time.perf_counter() - t)

        setattr(cls, name, timed)


def fake_forward(name: str) -> dict:
    """CPython runs the same Python code. Fake tensors skip the kernels, as
    Dynamo does when it traces."""
    from torch._subclasses import FakeTensorMode

    with FakeTensorMode(), torch.no_grad():
        model, kwargs = make(name)
        model(**kwargs)
        with clock.no_gc():
            return clock.summary(
                [clock.sample(lambda: model(**kwargs)) for _ in range(REPS)]
            )


def main() -> None:
    out, name, cpu = sys.argv[1:]
    clock.pin(int(cpu))
    torch.set_num_threads(1)
    result: dict = {"name": name}
    try:
        result["cpython"] = fake_forward(name)
    except Exception as e:
        result["cpython"] = {"error": clock.error(e)}

    from torch._dynamo import config
    from torch._dynamo.ir import cache
    from torch._dynamo.utils import counters

    model, kwargs = make(name)
    tracing = TracingClock()
    clear_graphs = cache.clear_all

    def once(on: bool, warm: bool) -> tuple[float, None]:
        # reset() makes Dynamo trace again. It also clears the recorded graphs,
        # except in a warm run.
        cache.clear_all = (lambda: None) if warm else clear_graphs
        torch._dynamo.reset()
        counters.clear()
        tracing.seconds = 0.0
        with config.patch(enable_method_specialization=on):
            got = torch.compile(model, backend="eager")(**kwargs)[0]
        if not torch.allclose(got, want, atol=1e-4):
            raise AssertionError("the output is different from eager")
        return tracing.seconds, None

    # key -> (flag, warm). A warm run needs the graphs of an on_first run.
    runs = {"off": (False, False), "on_first": (True, False), "on_warm": (True, True)}
    with torch.no_grad():
        want = model(**kwargs)[0]
        for key, args in runs.items():
            try:
                once(*args)
                result[key + "_breaks"] = sum(counters["graph_break"].values())
                if key == "on_warm":
                    result["m_cache"] = {
                        k.removeprefix("m_cache_"): v
                        for k, v in counters["m_cache"].items()
                        if v
                    }
                samples = []
                with clock.no_gc():
                    for _ in range(REPS):
                        samples.append(once(*args))
                result[key] = clock.summary(samples)
            except Exception as e:
                result[key] = {"error": clock.error(e)}
    with open(out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
