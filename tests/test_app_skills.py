from ice.app_skills import build_specialist_plan, specialist_action


def test_whatsapp_specialist_builds_contact_message_workflow():
    plan = build_specialist_plan("send hi message to the Brother contatct in whatsapp")

    assert plan is not None
    assert len(plan) == 1
    assert plan[0]["skill_operation"] == "whatsapp_send_message"
    assert plan[0]["skill_params"]["contact"] == "Brother"
    assert plan[0]["skill_params"]["message"] == "hi"


def test_whatsapp_specialist_maps_send_to_approval_gated_enter():
    plan = build_specialist_plan("send hi message to Brother contact in WhatsApp")

    action = specialist_action(plan[-1])

    assert action.action == "whatsapp_send_message"
    assert action.params == {"contact": "Brother", "message": "hi"}


def test_ambiguous_whatsapp_request_falls_back_to_generic_planner():
    assert build_specialist_plan("open WhatsApp") is None
