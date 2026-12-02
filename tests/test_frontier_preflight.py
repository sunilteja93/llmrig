import unittest

from _llmrig.preflight import assess


def payload(files, **extra):
    return {"sha": "a" * 40, "siblings": files, **extra}


def shard(i, size):
    return {"rfilename": f"model-{i:05d}-of-00002.safetensors", "size": size}


class FrontierPreflightTests(unittest.TestCase):
    def test_complete_sharded_weights(self):
        result = assess("example/model", payload([shard(1, 30 * 2**30), shard(2, 30 * 2**30)]), 48)
        assert result["artifact_size_bytes"] == 60 * 2**30
        assert result["serialized_weight_shortfall_bytes"] == 12 * 2**30
        assert result["weight_to_ram_ratio"] == 1.25
        assert result["serialized_weight_fit"] == "exceeds_ram"
        assert result["runtime_compatibility"] == "unknown"
        assert result["inference"] == "not_run"
        assert result["weight_downloads"] is False


    def test_incomplete_or_ambiguous_sets(self):
        for files in ([shard(1, 100)], [shard(1, 100), shard(1, 200), shard(2, 100)],
                      [shard(1, 100), shard(2, 100), {"rfilename": "alternate.safetensors", "size": 100}]):
            assert assess("example/model", payload(files), 48)["artifact_size_bytes"] is None


    def test_conflicting_size_metadata(self):
        item = shard(1, 100)
        item["lfs"] = {"size": 200}
        assert assess("example/model", payload([item, shard(2, 100)]), 48)["artifact_size_bytes"] is None


    def test_precision_and_unknown_ram(self):
        data = payload([{"rfilename": "model.safetensors", "size": 100}])
        result = assess("example/model", data, None, {"torch_dtype": "bfloat16"})
        assert result["precision"] == "BF16"
        assert result["precision_status"] == "declared_dtype"
        assert result["serialized_weight_fit"] == "unknown"
        for method in ("mxfp4", "mxfp8"):
            result = assess("example/model", data, 48, {"quantization_config": {"quant_method": method}})
            assert result["precision"] == method
        assert assess("example/bf16", data, 48)["precision"] is None


    def test_missing_revision(self):
        assert assess("example/model", {"siblings": [shard(1, 100), shard(2, 100)]}, 48)["artifact_size_bytes"] is None
