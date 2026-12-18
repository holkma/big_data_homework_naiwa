from unittest.mock import patch

from src import news


def test_news_links_share_a_parent_but_keep_their_own_timestamps():
    html = b"""<div class="datelist"><ul>
    2026-12-11 17:18 <a href="https://example.org/1">First sample headline</a><br>
    2026-12-10 14:05 <a href="https://example.org/2">Second sample headline</a><br>
    2026-12-10 <a href="https://example.org/3">Third sample headline</a><br>
    <a href="https://example.org/4">Undated sample headline</a>
    </ul></div>"""
    frame = news.parse_page(html, "600519", 1)
    assert frame["ts"].dt.strftime("%Y-%m-%d %H:%M").tolist() == [
        "2026-12-11 17:18",
        "2026-12-10 14:05",
        "2026-12-10 09:30",
    ]
    assert frame["ts_guess"].tolist() == [False, False, True]


def test_crawl_continues_past_a_page_newer_than_the_window():
    def page(day):
        return (
            f'<div class="datelist"><p>{day} 12:00 '
            '<a href="https://example.org/news">Sample corporate headline</a></p></div>'
        ).encode()

    with (
        patch.object(news, "SENT_START", "2026-12-01"),
        patch.object(news, "SENT_END", "2026-12-12"),
        patch.object(news, "page_done", return_value=False),
        patch.object(news, "mark"),
        patch.object(news, "log_row"),
        patch.object(news.time, "sleep"),
        patch.object(news, "fetch", side_effect=[page("2026-12-18"), page("2026-12-11")]) as fetch,
    ):
        collected = news.crawl_symbol("600519", 2, None)
    assert fetch.call_count == 2
    assert collected["ts"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-11"]
