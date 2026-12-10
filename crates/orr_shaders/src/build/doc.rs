//! Doc comments and visibility in Slang source, at the lines the compiler reports for a
//! declaration. Slang's reflection has neither, so they come from the text, by Slang's own
//! doc-comment rule (`ASTMarkupUtil`, after Doxygen): `///` lines or a `/** */` block right
//! above the declaration, attribute lines between them skipped, else a `///<` after it on its
//! line. Plain `//` comments are not docs.

/// The doc comment of the declaration on 1-based line `line` of a source's `lines`, as Markdown.
pub(crate) fn doc_at(lines: &[String], line: u32) -> Option<String> {
    let at = (line as usize).checked_sub(1)?;
    let decl = lines.get(at)?;
    let mut above = Vec::new();
    let mut i = at;
    while i > 0 && is_attribute(&lines[i - 1]) {
        i -= 1;
    }
    if let Some((start, end)) = block_above(lines, i) {
        for (j, l) in lines[start..=end].iter().enumerate() {
            let mut l = l.as_str();
            if j == 0 {
                l = l.split_once("/**").map_or("", |(_, rest)| rest);
            }
            if start + j == end {
                l = l.rsplit_once("*/").map_or(l, |(text, _)| text);
            }
            let l = l.trim();
            let l = l
                .strip_prefix('*')
                .map_or(l, |rest| rest.strip_prefix(' ').unwrap_or(rest));
            above.push(l.trim_end());
        }
    } else {
        while i > 0 {
            let l = lines[i - 1].trim_start();
            match l.strip_prefix("///") {
                Some(rest) if !rest.starts_with('<') && !rest.starts_with('/') => {
                    above.push(rest.strip_prefix(' ').unwrap_or(rest).trim_end());
                    i -= 1;
                }
                _ => break,
            }
        }
        above.reverse();
    }
    while above.first().is_some_and(|l| l.is_empty()) {
        above.remove(0);
    }
    while above.last().is_some_and(|l| l.is_empty()) {
        above.pop();
    }
    if !above.is_empty() {
        return Some(above.join("\n"));
    }
    decl.split_once("///<")
        .map(|(_, rest)| rest.trim().to_owned())
        .filter(|d| !d.is_empty())
}

/// Whether the declaration of `name` on 1-based line `line` of a source's `lines` is `public`:
/// the word stands before the name on the declaration's line, where orr's Slang keeps its
/// modifiers.
pub(crate) fn public_at(lines: &[String], line: u32, name: &str) -> bool {
    let Some(decl) = (line as usize).checked_sub(1).and_then(|at| lines.get(at)) else {
        return false;
    };
    let code = decl
        .split_once("//")
        .map_or(decl.as_str(), |(code, _)| code);
    let mut public = false;
    for word in code
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
    {
        if word == name {
            return public;
        }
        public |= word == "public";
    }
    false
}

/// The first and last lines of the `/** */` block that ends on the line above line index `at`.
/// A plain `/* */` comment there is no doc.
fn block_above(lines: &[String], at: usize) -> Option<(usize, usize)> {
    let end = at.checked_sub(1)?;
    if !lines[end].trim_end().ends_with("*/") {
        return None;
    }
    let start = (0..=end).rev().find(|&j| {
        let l = &lines[j];
        l.contains("/*") || (j < end && l.contains("*/"))
    })?;
    let open = lines[start].find("/*")?;
    (lines[start][open..].starts_with("/**") && !lines[start][open..].starts_with("/**/"))
        .then_some((start, end))
}

/// A line holding only attributes, as `[Host]` or `[vk::constant_id(1)]`.
pub(crate) fn is_attribute(line: &str) -> bool {
    let l = line.trim();
    l.starts_with('[') && l.ends_with(']')
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "\
// A note, not a doc.
/// The first struct.
///
/// Its second paragraph.
[Host]
public struct A
{
    uint x; ///< after the field
    /// above the field
    uint y; ///< ignored for the doc above
    // a plain comment
    uint z;
}
/** A block
 * over two lines. */
struct B {}
static const uint C = 1; // not a doc
public static const uint D = 2; ///< trailing
/* a plain block */
struct E {} ///< E's doc
";

    fn lines(source: &str) -> Vec<String> {
        source.lines().map(str::to_owned).collect()
    }

    /// Each form of Slang's rule, and the comments it leaves out.
    #[test]
    fn docs_follow_slangs_rule() {
        let source = lines(SOURCE);
        assert_eq!(
            doc_at(&source, 6).as_deref(),
            Some("The first struct.\n\nIts second paragraph.")
        );
        assert_eq!(doc_at(&source, 8).as_deref(), Some("after the field"));
        assert_eq!(doc_at(&source, 10).as_deref(), Some("above the field"));
        assert_eq!(doc_at(&source, 12), None);
        assert_eq!(
            doc_at(&source, 16).as_deref(),
            Some("A block\nover two lines.")
        );
        assert_eq!(doc_at(&source, 17), None);
        assert_eq!(doc_at(&source, 18).as_deref(), Some("trailing"));
        assert_eq!(doc_at(&source, 20).as_deref(), Some("E's doc"));
    }

    #[test]
    fn public_is_read_before_the_name() {
        let source = lines(SOURCE);
        assert!(public_at(&source, 6, "A"));
        assert!(!public_at(&source, 16, "B"));
        assert!(!public_at(&source, 17, "C"));
        assert!(public_at(&source, 18, "D"));
        assert!(!public_at(&lines("struct E {} // public"), 1, "E"));
    }
}
