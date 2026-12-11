import pytest

from tests.fixtures import emulator
from tests.utils.android_notification_evidence import (
    AnswerPost,
    active_answer_posts,
    answer_row_center,
)


@pytest.mark.parametrize(
    ("dump", "expected"),
    [
        (
            """  Notification List:
    NotificationRecord(0x1: pkg=com.android.chrome tag=p#http://localhost:9222/#1therapy-answer-available key=one: Notification)
      android.text=String (Your answer is ready.)
      mCreationTimeMs=100
      mUpdateTimeMs=200
    NotificationRecord(0x2: pkg=com.android.chrome tag=another-tag key=two: Notification)
      android.text=String (Your answer is ready.)
      mUpdateTimeMs=300

  Enqueued Notification List:
    NotificationRecord(0x3: pkg=com.android.chrome tag=p#http://localhost:9222/#1therapy-answer-available key=three: Notification)
      android.text=String (Your answer is ready.)
      mUpdateTimeMs=400
""",
            (AnswerPost("http://localhost:9222", "one", 200, 100),),
        ),
        (
            """  Notification List:
    NotificationRecord(0x1: pkg=other.app tag=p#http://localhost:9222/#1therapy-answer-available key=one: Notification)
      android.text=String (Your answer is ready.)
      mUpdateTimeMs=200
    NotificationRecord(0x2: pkg=com.android.chrome tag=p#http://localhost:9222/#1therapy-answer-available key=two: Notification)
      android.text=String (Something else.)
      mUpdateTimeMs=300
""",
            (),
        ),
    ],
)
def test_active_answer_post_uses_os_update_time_in_the_matching_record(
    dump: str, expected: tuple[AnswerPost, ...]
) -> None:
    assert active_answer_posts(dump, "Your answer is ready.") == expected


_ANSWER = "Your answer is ready."
_CHECKPOINT = "29.100000  100  200 I wm_activity_launch_time: [0,app,23]"
_FIRST_READ_NS = 29_700_000_000
_POST = AnswerPost("http://localhost:9222", "target", 100)
_SHADE = """<hierarchy>
  <node clickable="true" bounds="[0,0][300,300]">
    <node clickable="true" bounds="[0,0][100,100]">
      <node text="localhost:9221"/>
      <node text="Your answer is ready."/>
    </node>
    <node clickable="true" bounds="[0,100][100,200]">
      <node text="localhost:9222"/>
      <node text="Your answer is ready."/>
    </node>
  </node>
</hierarchy>"""


def test_shade_selects_the_answer_from_the_matching_origin() -> None:
    assert answer_row_center(_SHADE, _POST, _ANSWER) == (50, 150)


def test_shade_refuses_replacement_of_the_post_before_tapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post = AnswerPost(
        _POST.origin,
        "0|com.android.chrome|-1|p#http://localhost:9222/#1therapy-answer-available|10127",
        _POST.posted_ms,
    )

    def row(posted: int) -> str:
        return f"""  Notification List:
    NotificationRecord(0x1: pkg=com.android.chrome tag=p#http://localhost:9222/#1therapy-answer-available key={post.key}: Notification)
      android.text=String (Your answer is ready.)
      mUpdateTimeMs={posted}
"""

    stamps = iter([100, 101])
    commands: list[tuple[str, ...]] = []

    def adb(*args: str, timeout: int = 30) -> str:
        del timeout
        commands.append(args)
        if args[0] == "logcat":
            return _CHECKPOINT + "\n"
        return _SHADE if args[:2] == ("shell", "cat") else ""

    def no_sleep(_: float) -> None:
        return None

    def notifications(_: emulator.Device) -> str:
        return row(next(stamps))

    monkeypatch.setattr(emulator, "adb", adb)
    monkeypatch.setattr(emulator.time, "sleep", no_sleep)
    monkeypatch.setattr(emulator.Device, "notifications", notifications)
    with pytest.raises(AssertionError, match="changed before tap"):
        emulator.Device().tap_notification(
            post, _ANSWER, checkpoint=_CHECKPOINT, first_read_ns=_FIRST_READ_NS
        )
    assert all(args[:2] != ("shell", "input") for args in commands)


@pytest.mark.parametrize(
    "schedule",
    [
        "replaced",
        "original",
        "original-update",
        "truncated",
        "truncated-recreated",
        "truncated-delayed-recreation",
        "truncated-delayed-recreation-late-read",
        "checkpoint-evicted",
        "checkpoint-evicted-after-tap",
    ],
)
def test_shade_requires_a_click_on_the_measured_version(
    monkeypatch: pytest.MonkeyPatch, schedule: str
) -> None:
    expected_tap = schedule in {"original", "original-update"}
    created_ms = 29_000 if schedule == "original-update" else 29_500
    post = AnswerPost(
        "http://localhost:9222",
        "0|com.android.chrome|-1|p#http://localhost:9222/#1therapy-answer-available|10127",
        29_500,
        created_ms,
    )
    dump = f"""  Notification List:
    NotificationRecord(0x1: pkg=com.android.chrome tag=p#http://localhost:9222/#1therapy-answer-available key={post.key}: Notification)
      android.text=String (Your answer is ready.)
      mCreationTimeMs={created_ms}
      mUpdateTimeMs=29500
"""
    original = (
        "29.500900  100  200 I notification_enqueue: "
        "[10127,3400,com.android.chrome,-1,p#http://localhost:9222/#1therapy-answer-available,0,Notification(),0]\n"
    )
    replacement = original.replace("29.500900", "31.200700").replace("(),0]", "(),1]")
    delayed = schedule.startswith("truncated-delayed-recreation")
    first_read_ns = (
        31_201_000_000 if schedule.endswith("-late-read") else _FIRST_READ_NS
    )
    freshness = 1800 if expected_tap or delayed else 100
    recreated = schedule == "truncated-recreated" or delayed
    lifetime = freshness if recreated else 31_300 - created_ms
    clicked = "33.000900" if delayed else "31.300900"
    click = f"{clicked}  100  200 I notification_clicked: [{post.key},{lifetime},{freshness},100,0,1]\n"
    tapped = False

    def adb(*args: str, timeout: int = 30) -> str:
        nonlocal tapped
        del timeout
        if args[:2] == ("shell", "cat"):
            return _SHADE
        if args[:2] == ("shell", "input"):
            tapped = True
        if args[0] == "logcat":
            if args[-2:] == ("-t", "1"):
                return "--------- beginning of events\n" + _CHECKPOINT + "\n"
            prefix = _CHECKPOINT + "\n"
            if schedule == "checkpoint-evicted" or (
                schedule == "checkpoint-evicted-after-tap" and tapped
            ):
                return original + (click if tapped else "")
            if schedule.startswith("truncated"):
                enqueue = (
                    replacement.replace("(),1]", "(),0]") if recreated else replacement
                )
                return prefix + enqueue + (click if tapped else "")
            if not tapped:
                return prefix + original
            foreign = replacement.replace("localhost:9222", "localhost:9221")
            return (
                prefix
                + original
                + (replacement if schedule == "replaced" else foreign)
                + click
            )
        return ""

    def no_sleep(_: float) -> None:
        return None

    def notifications(_: emulator.Device) -> str:
        return dump

    monkeypatch.setattr(emulator, "adb", adb)
    monkeypatch.setattr(emulator.time, "sleep", no_sleep)
    monkeypatch.setattr(emulator.Device, "notifications", notifications)
    device = emulator.Device()
    checkpoint = device.notification_checkpoint()
    assert checkpoint == _CHECKPOINT
    if not expected_tap:
        with pytest.raises(
            emulator.NotificationTapUnresolved, match="replacement|measured|checkpoint"
        ):
            device.tap_notification(
                post, _ANSWER, checkpoint=checkpoint, first_read_ns=first_read_ns
            )
    else:
        assert (
            device.tap_notification(
                post, _ANSWER, checkpoint=checkpoint, first_read_ns=first_read_ns
            )
            == 31_300_900
        )
    assert tapped is (
        expected_tap or schedule in {"replaced", "checkpoint-evicted-after-tap"}
    )


def test_measured_dump_gets_its_time_from_android_in_one_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def adb(*args: str) -> str:
        assert args == ("shell", "date +%s%N && dumpsys notification --noredact")
        return "1796155200000123456\n  Notification List:\n"

    monkeypatch.setattr(emulator, "adb", adb)
    assert emulator.Device().timed_notifications() == (
        1796155200000123456,
        "  Notification List:\n",
    )
