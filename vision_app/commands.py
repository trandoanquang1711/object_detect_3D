import threading
import queue
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Tuple

class CmdType(Enum):
    SET_TARGET = auto()
    CLEAR = auto()
    HOLD = auto()
    TRACK = auto()
    QUIT = auto()
    SET_YOLO_EVERY = auto()
    SET_SAM_EVERY = auto()

@dataclass
class Command:
    type: CmdType
    value: Optional[object] = None

def parse_command(line: str) -> Optional[Command]:
    s = line.strip()
    if not s:
        return None

    low = s.lower()
    if low in ("quit", "q", "exit"):
        return Command(CmdType.QUIT)
    if low == "clear":
        return Command(CmdType.CLEAR)
    if low == "hold":
        return Command(CmdType.HOLD)
    if low == "track":
        return Command(CmdType.TRACK)

    # allow: yolo_every 5
    parts = s.split()
    if len(parts) == 2 and parts[0].lower() in ("yolo_every", "yolo-every"):
        try:
            n = int(parts[1])
            return Command(CmdType.SET_YOLO_EVERY, max(1, n))
        except:
            return None
    if len(parts) == 2 and parts[0].lower() in ("sam_every", "sam-every"):
        try:
            n = int(parts[1])
            return Command(CmdType.SET_SAM_EVERY, max(1, n))
        except:
            return None

    # default: treat the whole line as target prompt
    return Command(CmdType.SET_TARGET, s)

class PromptListener(threading.Thread):
    def __init__(self, q: "queue.Queue[Command]"):
        super().__init__(daemon=True)
        self.q = q

    def run(self):
        while True:
            try:
                line = input("\nTarget | clear | hold | track | yolo_every N | sam_every N | quit\n> ")
            except EOFError:
                line = "quit"
            cmd = parse_command(line)
            if cmd is not None:
                self.q.put(cmd)
