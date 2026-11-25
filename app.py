"""Web app entry point: ``streamlit run app.py -- --repo PATH``.

The app lives in ``codelocator/webapp.py`` so that ``codelocator ui`` can
start it from an installed package too.
"""

from codelocator.webapp import main

main()
