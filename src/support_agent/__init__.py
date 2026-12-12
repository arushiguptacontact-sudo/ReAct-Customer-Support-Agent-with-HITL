"""ReAct customer-support agent evaluated on tau2-bench."""

import os

from loguru import logger

from support_agent.config import get_settings

# Both lines must run before anything imports tau2, so they live here rather than in domains.py.
# tau2 reads its data directory once, at import time.
os.environ["TAU2_DATA_DIR"] = str(get_settings().tau2_data_dir)
# tau2 logs every tool response at DEBUG, which would put customer records in our logs.
logger.disable("tau2")
