from pathlib import Path

import numpy as np

from agent import decide_route, execute_tools
from calibration import pixel_to_base_coordinate
from rag import ManualRetriever
from scratch_path import extract_scratch_path
from vision import create_sample_image, detect_scratch


PROJECT_DIR = Path(__file__).resolve().parents[1]


def test_three_demo_routes(tmp_path: Path) -> None:
    expected = {
        "no_defect": "no_defect",
        "repairable": "execute",
        "severe": "diagnose",
    }
    for scene, route in expected.items():
        image = create_sample_image(tmp_path / f"{scene}.png", severity=scene)
        result = detect_scratch(image, tmp_path / f"{scene}_result.png")
        assert decide_route({"vision_result": result})["route"] == route


def test_repairable_scratch_path(tmp_path: Path) -> None:
    image = create_sample_image(tmp_path / "repairable.png", severity="repairable")
    result = extract_scratch_path(
        image_path=image,
        output_path=tmp_path / "repairable_path.png",
        spacing_px=8.0,
    )
    assert result["detected"] is True
    assert result["scan_point_count"] == 9
    assert 7.0 <= float(result["mean_spacing_pixels"]) <= 8.5


def test_camera_center_coordinate() -> None:
    base_point = pixel_to_base_coordinate(320, 240)
    assert np.allclose(base_point, [0.35, 0.0, 0.35], atol=1e-9)


def test_manual_retrieval_hits_severe_scratch(tmp_path: Path) -> None:
    retriever = ManualRetriever(
        manual_path=PROJECT_DIR / "manual.txt",
        index_path=tmp_path / "manual.index",
    )
    matches = retriever.search("严重划痕停机处理", top_k=1)
    assert matches
    assert str(matches[0]["title"]).startswith("[DOC-001]")


def test_severe_route_blocks_robot_motion() -> None:
    result = execute_tools(
        {
            "route": "diagnose",
            "pending_tool_calls": [
                {
                    "id": "safety-regression",
                    "function": {
                        "name": "move_robot_arm",
                        "arguments": '{"pixel_x": 320, "pixel_y": 240}',
                    },
                }
            ],
        }
    )
    assert "严重缺陷状态禁止" in str(result.get("error", ""))
