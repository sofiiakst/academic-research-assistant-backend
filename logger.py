import logging

def setup_logging():
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

def get_logger(name: str):
    setup_logging()
    return logging.getLogger(name)