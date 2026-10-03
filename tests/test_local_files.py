from pathlib import Path

from ice.app_skills.local_files import execute_operation, get_plan


def test_local_file_plan_never_mentions_google_drive():
    plan = get_plan("Create a new subfolder named agent-test in the scratch folder.")

    assert plan is not None
    assert plan[0]["skill"] == "local_files"
    assert "google" not in str(plan).lower()


def test_local_file_operations_are_root_confined(tmp_path):
    from ice.config import cfg

    object.__setattr__(cfg.local_files, "scratch_dir", Path(tmp_path))

    result = execute_operation({"operation": "create_text", "relative_path": "result.txt", "content": "PASS"})
    assert result.success is True
    assert (tmp_path / "result.txt").read_text(encoding="utf-8") == "PASS"

    blocked = execute_operation({"operation": "create_text", "relative_path": "..\\outside.txt", "content": "bad"})
    assert blocked.success is False


def test_generic_file_commands_use_deterministic_root_operations(tmp_path):
    from ice.config import cfg

    object.__setattr__(cfg.local_files, "scratch_dir", tmp_path)

    folder_plan = get_plan("create folder named ICE_BENCHMARK_TEST")
    assert folder_plan[0]["skill_operation"] == "create_folder"
    assert execute_operation(folder_plan[0]["skill_params"] | {"operation": "create_folder"}).success is True

    text_plan = get_plan("create a text file named test.txt with the word PASS")
    assert execute_operation(text_plan[0]["skill_params"] | {"operation": "create_text"}).success is True

    rename_plan = get_plan("rename test.txt to verification.txt")
    assert execute_operation(rename_plan[0]["skill_params"] | {"operation": "rename"}).success is True

    copy_plan = get_plan("copy verification.txt into the backup subfolder")
    assert execute_operation(copy_plan[0]["skill_params"] | {"operation": "copy"}).success is True
    assert (tmp_path / "backup" / "verification.txt").read_text(encoding="utf-8") == "PASS"

    delete_plan = get_plan("delete verification.txt")
    assert execute_operation(delete_plan[0]["skill_params"] | {"operation": "delete"}).success is True
    assert not (tmp_path / "verification.txt").exists()
