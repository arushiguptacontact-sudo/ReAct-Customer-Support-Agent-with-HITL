import subprocess
import sys

import pytest

from support_agent import domains
from support_agent.domains import ESCALATION_TOOL, Domain, Effect, load_environment, tool_effects


@pytest.mark.parametrize("domain", list(Domain))
def test_domain_loads_with_tools_policy_and_tasks(domain):
    env = load_environment(domain)
    effects = tool_effects(env, domain)
    assert env.get_policy()
    assert domains.load_tasks(domain)
    assert effects[ESCALATION_TOOL] is Effect.NONE
    assert Effect.IRREVERSIBLE in effects.values()


def test_unclassified_write_tool_is_rejected(monkeypatch):
    table = dict(domains.WRITE_EFFECTS[Domain.RETAIL])
    del table["cancel_pending_order"]
    monkeypatch.setitem(domains.WRITE_EFFECTS, Domain.RETAIL, table)
    with pytest.raises(ValueError, match="cancel_pending_order"):
        tool_effects(load_environment(Domain.RETAIL), Domain.RETAIL)


def test_environments_do_not_share_a_database():
    first, second = load_environment(Domain.RETAIL), load_environment(Domain.RETAIL)
    first.tools.db.orders.clear()
    assert second.tools.db.orders


def test_data_dir_is_set_whichever_module_is_imported_first():
    code = (
        "import support_agent.mcp_server.server;"
        "from support_agent.config import get_settings;"
        "from tau2.utils.utils import DATA_DIR; assert DATA_DIR == get_settings().tau2_data_dir"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
