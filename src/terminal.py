WIDTH = 76


# Display a main section heading with horizontal separators.
def section(title):

    print()
    print("=" * WIDTH)
    print(title.center(WIDTH))
    print("=" * WIDTH)


# Display a subsection heading with a lighter separator.
def subsection(title):

    print()
    print(title)
    print("-" * WIDTH)


# Display a formatted DataFrame with four decimal places.
def show_table(frame, *, index=False):

    print(frame.to_string(
        index=index,
        float_format="{:.4f}".format
    ))