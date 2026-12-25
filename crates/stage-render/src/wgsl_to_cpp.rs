// Turns the subset of WGSL used by `sky.wgsl` into C++ that CUDA, Metal and CPU compilers accept,
// so every path tracer draws the same sky as the rasterizer. The build scripts of the backends and
// a test include this file. `native/pt/sky_types.h` provides the types and functions that the
// result needs. Every function gets the launch parameters as its first argument.

const TYPES: [(&str, &str); 8] = [
    ("vec2<f32>", "v2"),
    ("vec3<f32>", "v3"),
    ("vec4<f32>", "v4"),
    ("vec2<i32>", "i2"),
    ("vec3<i32>", "i3"),
    ("vec3<u32>", "u3"),
    ("f32", "float"),
    ("i32", "int"),
];
const SWIZZLES: [&str; 7] = ["xyz", "xy", "zw", "xz", "yz", "rgb", "yzx"];

fn tokens(line: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        let mut token = c.to_string();
        if c.is_ascii_alphanumeric() || c == '_' {
            let number = c.is_ascii_digit();
            while let Some(&next) = chars.peek() {
                let exponent = number && next == '-' && token.ends_with('e');
                if !(next.is_ascii_alphanumeric()
                    || next == '_'
                    || number && next == '.'
                    || exponent)
                {
                    break;
                }
                token.push(next);
                chars.next();
            }
        }
        out.push(token);
    }
    out
}

fn body(line: &str, functions: &[String]) -> String {
    let mut out = String::new();
    // Closing brackets of `frame.sky[..]` become parentheses.
    let mut open: Vec<bool> = Vec::new();
    let tokens = tokens(line);
    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i].as_str();
        let after_dot = i > 0 && tokens[i - 1] == ".";
        if token == "frame" && tokens.get(i + 1).is_some_and(|dot| dot == ".") {
            let field = &tokens[i + 2];
            out.push_str("frame_");
            out.push_str(field);
            i += 3;
            if field == "sky" {
                assert_eq!(tokens[i], "[", "{line}");
                out.push_str("(launch, ");
                open.push(true);
                i += 1;
            } else {
                out.push_str("(launch)");
            }
            continue;
        }
        match token {
            "let" => out.push_str("const auto"),
            "var" => out.push_str("auto"),
            "[" => {
                open.push(false);
                out.push('[');
            }
            "]" => out.push(if open.pop() == Some(true) { ')' } else { ']' }),
            _ if after_dot && SWIZZLES.contains(&token) => {
                out.push_str(token);
                out.push_str("()");
            }
            _ if token.as_bytes()[0].is_ascii_digit()
                && (token.contains('.') || token.contains("e-")) =>
            {
                out.push_str(token);
                out.push('f');
            }
            _ if functions.iter().any(|name| name == token)
                && tokens.get(i + 1).is_some_and(|next| next == "(") =>
            {
                out.push_str(token);
                out.push_str("(launch");
                if tokens.get(i + 2).is_some_and(|next| next != ")") {
                    out.push_str(", ");
                }
                i += 1;
            }
            _ => out.push_str(token),
        }
        i += 1;
    }
    out
}

/// `name: type` to `type name`.
fn declaration(text: &str) -> String {
    let (name, kind) = text.split_once(':').expect("a typed declaration");
    format!("{} {}", kind.trim(), name.trim())
}

pub fn wgsl_to_cpp(source: &str) -> String {
    let mut code = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    code = code.replace("bitcast<vec3<u32>>", "as_u3");
    for (wgsl, cpp) in TYPES {
        code = code.replace(wgsl, cpp);
    }
    let functions: Vec<String> = code
        .lines()
        .filter_map(|line| line.strip_prefix("fn ")?.split_once('('))
        .map(|(name, _)| name.to_owned())
        .collect();
    let mut prototypes = String::new();
    let mut out = String::new();
    for line in code.lines() {
        if let Some(rest) = line.strip_prefix("fn ") {
            let (name, rest) = rest.split_once('(').expect("a parameter list");
            let (parameters, result) = rest.split_once(") -> ").expect("a result type");
            let parameters: Vec<_> = std::iter::once("PT_PARAMS launch".to_owned())
                .chain(
                    parameters
                        .split(',')
                        .filter(|part| !part.trim().is_empty())
                        .map(declaration),
                )
                .collect();
            let head = format!(
                "SKY_FN {} {name}({})",
                result.trim_end_matches('{').trim(),
                parameters.join(", ")
            );
            prototypes.push_str(&format!("{head};\n"));
            out.push_str(&format!("{head} {{\n"));
        } else if let Some(rest) = line.strip_prefix("const ") {
            let (declared, value) = rest.split_once('=').expect("a value");
            let name = declared.split(':').next().unwrap_or_default().trim();
            let value = body(value.trim().trim_end_matches(';'), &functions);
            prototypes.push_str(&format!("#define {name} ({value})\n"));
        } else {
            out.push_str(&body(line, &functions));
            out.push('\n');
        }
    }
    format!("{prototypes}\n{out}")
}

#[cfg(test)]
mod tests {
    use super::wgsl_to_cpp;

    #[test]
    fn nothing_of_the_sky_shader_is_left_untranslated() {
        let cpp = wgsl_to_cpp(include_str!("sky.wgsl"));
        for left in ["fn ", "let ", "var ", "vec", "f32", "i32", "frame.", "->"] {
            let found = cpp.lines().find(|line| {
                line.match_indices(left).any(|(at, _)| {
                    !line[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
                })
            });
            assert_eq!(found, None, "{left}");
        }
        assert!(cpp.contains("SKY_FN v3 full_sky(PT_PARAMS launch, v3 ray, float pixel,"));
        assert!(cpp.contains("cloud_threshold(launch)"));
        assert!(cpp.contains("star_sky(launch, ray, pixel)"));
        assert_eq!(
            wgsl_to_cpp("    let a = frame.sky[12 + i * 2].xyz * 1e-6;").trim(),
            "const auto a = frame_sky(launch, 12 + i * 2).xyz() * 1e-6f;"
        );
    }
}
