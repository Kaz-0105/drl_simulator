from pathlib import Path
from libs.logging_config import configure_logging

def main():
    root_dir = Path(__file__).parent
    configure_logging(root_dir / 'logs' / 'simulator.log')
    from objects.vissim import Vissim

    vissim = Vissim(root_dir)
    vissim.run()
    return

if __name__ == "__main__":
    main()
