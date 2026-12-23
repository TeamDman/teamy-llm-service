use super::*;

fn text(text: &str) -> PromptPart {
    PromptPart::Text {
        text: text.to_owned(),
    }
}
fn image(path: &str) -> PromptPart {
    PromptPart::Image {
        path: path.to_owned(),
    }
}

#[test]
fn direct_paths_preserve_exact_text_and_image_order() -> eyre::Result<()> {
    let rendered = render_template(
        r#"Before: {% image "images/before image.png" %} After: {% image 'images/after.png' %} Explain."#,
        &[],
    )?;
    assert_eq!(
        rendered.parts,
        vec![
            text("Before: "),
            image("images/before image.png"),
            text(" After: "),
            image("images/after.png"),
            text(" Explain."),
        ]
    );
    assert_eq!(rendered.version, 1);
    assert_eq!(rendered.template_profile, TEMPLATE_PROFILE);
    assert!(!rendered.images_inspected);
    Ok(())
}

#[test]
fn paths_are_not_canonicalized_unescaped_or_opened() -> eyre::Result<()> {
    let rendered = render_template(
        r#"{% image "folder\missing image.png" %}{% image "../missing.png" %}"#,
        &[],
    )?;
    assert_eq!(
        rendered.parts,
        vec![image(r"folder\missing image.png"), image("../missing.png")]
    );
    Ok(())
}

#[test]
fn interpolation_never_executes_image_markup_or_other_liquid() -> eyre::Result<()> {
    let payload = r#"{% image "private.png" %}{{ another }}"#;
    let variables = vec![("question".to_owned(), payload.to_owned())];
    let rendered = render_template("Answer: {{ question }}", &variables)?;
    assert_eq!(rendered.parts, vec![text(&format!("Answer: {payload}"))]);
    Ok(())
}

#[test]
fn skipped_branch_does_not_emit_or_inspect_missing_image() -> eyre::Result<()> {
    let rendered = render_template(
        r#"{% if false %}{% image "not-present.png" %}{% elsif false %}never{% else %}visible{% endif %}{% unless true %}{% image "also-missing.png" %}{% endunless %}"#,
        &[],
    )?;
    assert_eq!(rendered.parts, vec![text("visible")]);
    assert!(!rendered.images_inspected);
    Ok(())
}

#[test]
fn loop_emits_repeated_paths_in_position_and_preserves_loop_metadata() -> eyre::Result<()> {
    let rendered = render_template(
        r#"{% for item in (1..3) %}{{ forloop.index }}:{% image "same.png" %};{% endfor %}"#,
        &[],
    )?;
    assert_eq!(
        rendered.parts,
        vec![
            text("1:"),
            image("same.png"),
            text(";2:"),
            image("same.png"),
            text(";3:"),
            image("same.png"),
            text(";"),
        ]
    );
    Ok(())
}

#[test]
fn assign_filters_and_loop_order_preserve_typed_parts() -> eyre::Result<()> {
    let rendered = render_template(
        r#"{% assign words = "a,b,c" | split: "," %}{% for word in words offset:1 limit:2 reversed %}{{ word | upcase }}{% image "same.png" %}{% endfor %}"#,
        &[],
    )?;
    assert_eq!(
        rendered.parts,
        vec![text("C"), image("same.png"), text("B"), image("same.png")]
    );
    Ok(())
}

#[test]
fn nested_loop_metadata_and_else_are_defined() -> eyre::Result<()> {
    let rendered = render_template(
        "{% for a in (1..2) %}{% for b in (1..1) %}{{ forloop.parentloop.index }}{{ forloop.index }}{% endfor %}{% endfor %}{% for x in (2..1) %}never{% else %}empty{% endfor %}",
        &[],
    )?;
    assert_eq!(rendered.parts, vec![text("1121empty")]);
    Ok(())
}

#[test]
fn raw_and_comments_never_emit_image_parts() -> eyre::Result<()> {
    let rendered = render_template(
        r#"{% raw %}{% image "raw.png" %}{{ raw }}{% endraw %}{% comment %}{% image "comment.png" %}{% endcomment %}"#,
        &[],
    )?;
    assert_eq!(
        rendered.parts,
        vec![text(r#"{% image "raw.png" %}{{ raw }}"#)]
    );
    Ok(())
}

#[test]
fn whitespace_control_applies_without_moving_images() -> eyre::Result<()> {
    let rendered = render_template(" A \n{%- image 'one.png' -%}\n B ", &[])?;
    assert_eq!(
        rendered.parts,
        vec![text(" A"), image("one.png"), text("B ")]
    );
    Ok(())
}

#[test]
fn image_tag_requires_one_nonempty_quoted_path() {
    for source in [
        "{% image %}",
        "{% image filename %}",
        "{% image 42 %}",
        "{% image '' %}",
        "{% image '   ' %}",
        "{% image 'one.png' 'two.png' %}",
        "{% image 'one.png' | upcase %}",
        "{% image 'line\nbreak.png' %}",
        "{% image 'unterminated %}",
    ] {
        assert!(
            render_template(source, &[]).is_err(),
            "Unexpectedly accepted: {source}"
        );
    }
}

#[test]
fn excluded_liquid_constructs_fail_at_parse_time_even_in_false_branches() {
    for source in [
        "{% capture x %}text{% endcapture %}",
        "{% ifchanged %}text{% endifchanged %}",
        "{% include 'other' %}",
        "{% render 'other' %}",
        "{% if false %}{% capture x %}text{% endcapture %}{% endif %}",
        "{{ 'a' | replace: 'a', 'b' }}",
    ] {
        assert!(
            render_template(source, &[]).is_err(),
            "Unexpectedly accepted: {source}"
        );
    }
}

#[test]
fn source_variables_text_and_path_limits_are_enforced() {
    assert!(render_template(&"x".repeat(MAX_TEMPLATE_BYTES + 1), &[]).is_err());
    assert!(
        render_template(
            "{{ x }}",
            &[("x".to_owned(), "x".repeat(MAX_VARIABLE_BYTES))]
        )
        .is_err()
    );
    let source = format!("{{% image '{}' %}}", "x".repeat(MAX_IMAGE_PATH_BYTES + 1));
    assert!(render_template(&source, &[]).is_err());
    let variables = [(
        "large".to_owned(),
        "x".repeat(MAX_RENDERED_TEXT_BYTES / 2 + 1),
    )];
    assert!(render_template("{{ large }}{{ large }}", &variables).is_err());
    let boundary =
        render_template(&"x".repeat(MAX_TEMPLATE_BYTES), &[]).expect("Exact text limit is allowed");
    assert_eq!(boundary.parts, vec![text(&"x".repeat(MAX_TEMPLATE_BYTES))]);
}

#[test]
fn image_occurrence_limit_checks_executed_tags_not_unique_paths() {
    let boundary = format!(
        "{{% for i in (1..{MAX_IMAGE_OCCURRENCES}) %}}{{% image 'same.png' %}}{{% endfor %}}"
    );
    assert_eq!(
        render_template(&boundary, &[])
            .expect("Boundary accepted")
            .parts
            .len(),
        MAX_IMAGE_OCCURRENCES
    );
    let oversized = format!(
        "{{% for i in (1..{}) %}}{{% image 'same.png' %}}{{% endfor %}}",
        MAX_IMAGE_OCCURRENCES + 1
    );
    assert!(render_template(&oversized, &[]).is_err());
}

#[test]
fn ranges_and_empty_loops_have_bounded_work() {
    assert!(
        render_template(
            "{% for x in (1..9223372036854775807) limit:1 %}{% endfor %}",
            &[]
        )
        .is_err()
    );
    assert!(
        render_template(
            "{% for x in (1..1000) %}{% for y in (1..1000) %}{% endfor %}{% endfor %}",
            &[]
        )
        .is_err()
    );
    assert!(render_template("{% for x in (1..2) limit:-1 %}x{% endfor %}", &[]).is_err());
}

#[test]
fn filters_cannot_hide_unbounded_intermediate_strings_in_assignments() {
    let variables = [("value".to_owned(), "x".repeat(MAX_RENDERED_TEXT_BYTES / 2))];
    assert!(render_template("{% assign doubled = value | append: value %}{% assign oversized = doubled | append: doubled %}", &variables).is_err());
}

#[test]
fn variable_names_and_duplicates_are_explicit_errors() {
    for variables in [
        vec![("".to_owned(), "a".to_owned())],
        vec![("a.b".to_owned(), "a".to_owned())],
        vec![
            ("a".to_owned(), "one".to_owned()),
            ("a".to_owned(), "two".to_owned()),
        ],
    ] {
        assert!(render_template("{{ a }}", &variables).is_err());
    }
    let too_many: Vec<_> = (0..=MAX_VARIABLES)
        .map(|index| (format!("var_{index}"), String::new()))
        .collect();
    assert!(render_template("plain", &too_many).is_err());
}

#[test]
fn block_depth_and_marker_budgets_are_bounded() {
    let deep = format!(
        "{}text{}",
        "{% if true %}".repeat(MAX_BLOCK_DEPTH + 1),
        "{% endif %}".repeat(MAX_BLOCK_DEPTH + 1)
    );
    assert!(render_template(&deep, &[]).is_err());
    assert!(render_template(&"{{ 'x' }}".repeat(MAX_TEMPLATE_MARKERS + 1), &[]).is_err());
}

#[test]
fn failed_and_concurrent_renders_do_not_share_collector_state() -> eyre::Result<()> {
    assert!(render_template("{% image 'discarded.png' %}{{ missing }}", &[]).is_err());
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|index| {
                scope.spawn(move || {
                    let source = format!("{index}{{% image '{index}.png' %}}done");
                    let expected = vec![
                        text(&index.to_string()),
                        image(&format!("{index}.png")),
                        text("done"),
                    ];
                    assert_eq!(
                        render_template(&source, &[])
                            .expect("Concurrent render succeeded")
                            .parts,
                        expected
                    );
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("Render thread succeeded");
        }
    });
    assert_eq!(render_template("fresh", &[])?.parts, vec![text("fresh")]);
    Ok(())
}

#[test]
fn preview_json_has_versioned_typed_parts() -> eyre::Result<()> {
    let preview = render_template("Explain {% image 'one.png' %}", &[])?;
    let json = facet_json::to_string(&preview)?;
    assert!(json.contains("\"kind\":\"text\""));
    assert!(json.contains("\"kind\":\"image\""));
    assert!(json.contains("\"images-inspected\":false"));
    assert_eq!(facet_json::from_str::<RenderedPrompt>(&json)?, preview);
    Ok(())
}
