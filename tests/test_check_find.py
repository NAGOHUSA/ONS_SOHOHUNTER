"""A find that is already known must never look new (2026-12-31: SOHO-3785, seen in 2012, confirmed in 2019, was filed again)."""
import importlib.util
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_find", ROOT / "scripts/check_find.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

LIST = """3784  EMAIL  Jun22,19     P.Berrett      C2     NonGrp  Jul08,15
3785  EMAIL  Jul13,19     P.Berrett      C2     NonGrp  Jan04,12
2390  Nov12,12 14:12:09    K.Battams      C2   Kreutz   Nov12,12
N/A*  Aug20,12 10:31:28    P.Sun         C2    NonGrp   Aug20,12
0224     M. Oates       C2    Kreutz  97/10/21-22 2252-0008"""
NRL_3785 = """ 2012-01-04 06:36:06  C2   1004.87  137.19
 2012-01-04 07:12:05  C2    968.08  158.06
 2012-01-04 08:00:05  C2    914.48  188.51
 2012-01-04 08:36:05  C2    871.04  215.04
 2012-01-04 09:24:05  C2    807.90  253.55"""
FIND = C.parse_track("2012-01-04", "0636 1005 886;0712 969 865;0800 915 834;0836 872 808;0924 808 769")


def near(d):
    return C.confirmed_near(LIST, date.fromisoformat(d), date.fromisoformat(d))


def test_goes_by_the_date_of_the_images_not_of_the_confirmation():
    assert [x[:4] for x in near("2012-01-04")] == ["3785"]
    assert near("2019-07-13") == []
    assert [x[:4] for x in near("1997-10-22")] == ["0224"]
    assert any(a <= date(2003, 12, 1) <= b for a, b in C.all_image_dates("0699 12/01/03 10:28:44 M. Boschat C2 Kreutz"))
    assert C.image_dates("2246 Feb28,12 13:08:52 B.Zhou C3,C2 Kreutz Feb29-Mar01,12") == (date(2012, 2, 29), date(2012, 3, 1))
    assert C.image_dates("2219* Jan01,12 10:39UT S.Liwo C3,C2 Kreutz Dec31-Jan1,12")[1] >= date(2012, 1, 1)


def test_the_missed_comet_is_known_now():
    assert C.verdict(FIND, near("2012-01-04"), {"3785": C.parse_positions(NRL_3785)}, [])[0] == "KNOWN"


def test_what_cannot_be_compared_is_never_clear():
    assert C.verdict(FIND, near("2012-01-04"), {"3785": None}, [])[0] == "LOOK"
    assert C.verdict(FIND, near("2012-08-20"), {}, [])[0] == "LOOK"                # a line with no number
    assert C.verdict(FIND, [], {}, [("r", "Potential Comet", [])])[0] == "LOOK"


def test_filed_reports_count_too_and_a_free_day_is_clear():
    assert C.verdict(FIND, [], {}, [("r", "Potential Comet", FIND[1:4])])[0] == "KNOWN"
    assert C.verdict(FIND, [], {}, [])[0] == "CLEAR"
    far = [(t, x - 400, y - 300) for t, x, y in FIND]
    assert C.verdict(FIND, near("2012-01-04"), {"3785": far}, [])[0] == "CLEAR"
