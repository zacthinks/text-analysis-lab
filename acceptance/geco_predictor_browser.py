"""Live GeCo predictor controls against the pinned installed candidate."""
import shutil
import threading

import pandas as pd
import pytest
from werkzeug.serving import make_server


def test_predictor_browser(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    chrome = next((p for n in ("google-chrome", "chromium", "chromium-browser")
                   if (p := shutil.which(n))), None)
    assert chrome, "Chrome/Chromium required"
    from geometric_coder import CountGeometry, GeometricCoder
    from geometric_coder.ui.app import create_app

    project = GeometricCoder.create(
        project_dir=tmp_path / "predictor-browser.geco",
        data=pd.DataFrame({"row_id": list(range(8)), "text": [
            "clear helpful", "excellent clear", "good useful", "great helpful",
            "bad confusing", "weak terrible", "poor unclear", "bad weak",
        ]}),
        keys=["row_id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    code = project.create_code("quality")
    observations = project.database.list_observations()
    for i in (0, 1, 4, 5):
        project.annotate(int(observations[i]["observation_id"]), code,
                         "positive" if i < 4 else "negative")
    session = int(project.sessions()[0]["session_id"])
    project.patch_session_state(session, {
        "workspace": "focus", "focus_construct_id": code, "focus_code_id": code,
        "focus_auto_retrain": False, "focus_tune_hyperparameters": False,
    })
    app = create_app(project)
    server = make_server("127.0.0.1", 0, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as runner:
            browser = runner.chromium.launch(executable_path=chrome, headless=True,
                                             args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            def select(component, label):
                page.locator(component).click()
                page.get_by_text(label, exact=True).last.click()
            try:
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.get_by_text("Develop", exact=True).first.click()
                page.locator("#focus-new-classifier-button").wait_for(state="visible")
                for name, features in (("Browser forest integer", "1"),
                                       ("Browser forest fraction", "1.0")):
                    page.locator("#focus-new-classifier-button").click()
                    page.locator("#classifier-spec-modal").wait_for(state="visible")
                    page.locator("#classifier-spec-name").fill(name)
                    select("#classifier-spec-algorithm", "Random forest")
                    page.locator("#classifier-spec-forest-features").fill(features)
                    page.locator("#classifier-spec-forest-trees").fill("9")
                    page.locator("#classifier-spec-save").click()
                    page.locator("#classifier-spec-modal").wait_for(state="hidden")
                specs = {r["name"]: r for r in project.classifier_specs(code_id=code)}
                members = [specs[n] for n in ("Browser forest integer", "Browser forest fraction")]
                assert type(members[0]["hyperparameters"]["max_features"]) is int
                assert type(members[1]["hyperparameters"]["max_features"]) is float
                project.train_classifiers(code_id=code,
                    classifier_spec_ids=[int(m["classifier_spec_id"]) for m in members])
                page.locator("#focus-new-committee").click()
                page.locator("#committee-create-modal").wait_for(state="visible")
                page.locator("#committee-name").fill("Browser tree")
                for m in members:
                    page.locator("#committee-members label").filter(has_text=m["name"]).locator("input").check()
                select("#committee-aggregation", "Decision tree stacking")
                page.locator("#committee-save").click()
                page.locator("#committee-create-modal").wait_for(state="hidden")
                committee = next(r for r in project.classifier_committees(code) if r["name"] == "Browser tree")
                cid = int(committee["committee_id"])
                assert committee["aggregation"] == "decision_tree_stack"
                page.wait_for_function("() => document.querySelector('#focus-committee-dropdown')?.innerText.includes('Browser tree')")
                assert page.locator("#focus-committee-dropdown").inner_text().find("Browser tree") >= 0
                tune = page.locator("#focus-tune-hyperparameters input")
                tune.uncheck()
                page.locator("#focus-train-committee").click()
                page.wait_for_function("() => document.querySelector('#focus-committee-badge')?.innerText === 'Current'")
                first = project.database.latest_classifier_committee_fit(committee_id=cid, code_id=code)
                assert first["training_snapshot"]["aggregation_fit"]["selection"]["method"] == "fixed"
                tune.check()
                page.locator("#focus-train-committee").click()
                page.wait_for_function("(id) => document.querySelector('#focus-committee-train-status')?.innerText.includes('Trained learned committee aggregation #') && !document.querySelector('#focus-committee-train-status').innerText.includes('#' + id + '.')", arg=first["committee_fit_id"])
                second = project.database.latest_classifier_committee_fit(committee_id=cid, code_id=code)
                assert second["committee_fit_id"] != first["committee_fit_id"]
                assert second["training_snapshot"]["aggregation_fit"]["selection"]["method"] == "oof_matrix_cv"
                select("#focus-recommendation-source", "Selected committee")
                page.locator("#focus-most-likely").click()
                page.wait_for_function("() => document.querySelector('#focus-recommendation-status')?.innerText.trim().length > 0")
                assert project.database.latest_classifier_committee_fit(committee_id=cid, code_id=code)["committee_fit_id"] == second["committee_fit_id"]
                page.screenshot(path="predictor-browser-success.png", full_page=True)
                assert not errors, errors
            except Exception:
                page.screenshot(path="predictor-browser-failure.png", full_page=True)
                print("Browser errors:", errors)
                raise
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
