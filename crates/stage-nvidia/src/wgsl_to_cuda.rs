// Turns the subset of WGSL used by `stage-render/src/sky.wgsl` into C++ for CUDA, so the path
// tracer draws the same sky as the rasterizer. The build script and a test include this file.
// `native/sky_types.h` provides the vector types and functions that the result needs.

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

fn body(line: &str) -> String {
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
                out.push('(');
                open.push(true);
                i += 1;
            } else {
                out.push_str("()");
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

pub fn wgsl_to_cuda(source: &str) -> String {
    let mut code = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    code = code.replace("bitcast<vec3<u32>>", "as_u3");
    for (wgsl, cuda) in TYPES {
        code = code.replace(wgsl, cuda);
    }
    let mut prototypes = String::new();
    let mut out = String::new();
    for line in code.lines() {
        if let Some(rest) = line.strip_prefix("fn ") {
            let (name, rest) = rest.split_once('(').expect("a parameter list");
            let (parameters, result) = rest.split_once(") -> ").expect("a result type");
            let parameters: Vec<_> = parameters
                .split(',')
                .filter(|part| !part.trim().is_empty())
                .map(declaration)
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
            let value = body(value.trim().trim_end_matches(';'));
            prototypes.push_str(&format!("#define {name} ({value})\n"));
        } else {
            out.push_str(&body(line));
            out.push('\n');
        }
    }
    format!("{prototypes}\n{out}")
}
