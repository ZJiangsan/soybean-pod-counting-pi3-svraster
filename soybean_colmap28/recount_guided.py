"""Apply the shared strict rule to one completed guided reconstruction."""
import argparse
from pathlib import Path
from common import read
import strict

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('guided_run', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('index', type=int, choices=range(28))
    args = parser.parse_args()
    i = args.index
    src = args.guided_run.resolve()
    case = read(Path(__file__).with_name('cases.json'))[i]
    original = read(src/'code/cases.json')[i]
    if (case['name'] != original['name'] or
            case['ids'] != original['reference']['all']['frame_ids']):
        raise ValueError('Unexpected plant or frame order')
    work = (src/str(i)/'counting').resolve(strict=True)
    out = args.destination/str(i)
    out.mkdir(parents=True, exist_ok=False)
    (out/'code').mkdir()
    (out/'code/cases.json').symlink_to(Path(__file__).resolve().with_name('cases.json'))
    (out/str(i)).mkdir()
    (out/str(i)/'counting').symlink_to(work, target_is_directory=True)
    strict.process(out, i)

if __name__ == '__main__':
    main()
