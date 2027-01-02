"""Measure target visibility and false inclusions after search clipping."""

from pico.log_focus import search_excerpt


def visible(focus, rows):
    text = "x" * 1500 + "\n" + "\n".join(rows) + "\n" + "z" * 2100
    return search_excerpt(text, 1200, focus)


def cases():
    for name in ("go", "get", "put", "run"):
        definition = f"a.py:4:def {name}(value): return value"
        call = f"a.py:9:return {name}(value)"
        for rows in ((definition, call), (call, definition)):
            yield "short", f"repair {name}", rows, definition
            yield "short", f"find {name} calls", rows, call

    for requested, target, other in (
        ("cart.py", "src/cart.py", "src/mycart.py"),
        ("orders.py", "src/orders.py", "src/cart.py"),
        ("api/cart.py", "src/api/cart.py", "src/ui/cart.py"),
        ("api/cart.py", r"C:\repo\api\cart.py", r"C:\repo\ui\cart.py"),
    ):
        first = f"{target}:4:def checkout(value):"
        second = f"{other}:9:def checkout(value):"
        for rows in ((first, second), (second, first)):
            yield "path", f"repair checkout in {requested}", rows, first

    for focus, source in (
        ("repair the server", "def the():"),
        ("find all calls", "return all(items)"),
        ("repair checkout in api.py", "def api():"),
        ("repair get", "def forget():"),
        ("repair get", "# def get():"),
        ("find get calls", 'msg = "get()"'),
        ("repair get", "def helper(get):"),
        ("find get calls", "return get_data()"),
        ("inspect run", "def run():"),
        ("repair checkout in cart.py", "def unrelated():"),
    ):
        yield "noise", focus, (f"cart.py:2:{source}",), None


def main():
    for group in ("short", "path", "noise"):
        results = []
        for kind, focus, rows, target in cases():
            if group == kind:
                sent = visible(focus, rows)
                results.append((target or rows[0]) in sent)
        print(group, sum(results), len(results))


if __name__ == "__main__":
    main()
