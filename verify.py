from streamlit.testing.v1 import AppTest

a = AppTest.from_file("app.py", default_timeout=45).run()
assert not a.exception
for site in ["Sukkur", "Guddu", "Kotri"]:
    a.sidebar.selectbox[0].select(site).run()
    assert not a.exception
    d = a.dataframe[0].value
    print(
        site,
        [m.value for m in a.metric],
        len(d),
        d.loc[d["Gauge m³/s"].idxmax(), "Report date"],
        d.loc[d["Simulated m³/s"].idxmax(), "Report date"],
    )
    assert len(d) == 23
    import pandas as pd

    pd.testing.assert_frame_equal(
        d.assign(Site=site), pd.read_csv("results/" + site + ".csv"), check_dtype=False
    )
a.sidebar.radio[1].set_value("Model experiments").run()
assert not a.exception
a.sidebar.radio[1].set_value("Original dashboard").run()
assert not a.exception
