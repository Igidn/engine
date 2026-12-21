#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine {
namespace {

// ---------------------------------------------------------------- metadata

const GgufValue* find_meta(const std::map<std::string, GgufValue>& metadata,
                          std::string_view key) {
  const auto it = metadata.find(std::string(key));
  return it == metadata.end() ? nullptr : &it->second;
}

std::optional<std::uint64_t> meta_u64(const std::map<std::string, GgufValue>& metadata,
                                     std::string_view key) {
  const GgufValue* value = find_meta(metadata, key);
  return value == nullptr ? std::nullopt : value->as_u64();
}

std::optional<std::string> meta_string(const std::map<std::string, GgufValue>& metadata,
                                      std::string_view key) {
  const GgufValue* value = find_meta(metadata, key);
  if (value == nullptr) return std::nullopt;
  const std::string* text = value->as_string();
  return text == nullptr ? std::nullopt : std::optional<std::string>(*text);
}

// ------------------------------------------------------------- text helpers

std::string_view trim_view(std::string_view text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
    text.remove_prefix(1);
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
    text.remove_suffix(1);
  return text;
}

std::string trim_copy(std::string_view text) { return std::string(trim_view(text)); }

void ltrim_in_place(std::string& text) {
  const std::size_t first = text.find_first_not_of(" \t\r\n");
  text = first == std::string::npos ? std::string() : text.substr(first);
}

void rtrim_in_place(std::string& text) {
  const std::size_t last = text.find_last_not_of(" \t\r\n");
  text = last == std::string::npos ? std::string() : text.substr(0, last + 1);
}

std::vector<std::string> split_utf8(std::string_view text) {
  std::vector<std::string> symbols;
  for (std::size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::size_t length = 1;
    if ((lead & 0x80) == 0) length = 1;
    else if ((lead & 0xE0) == 0xC0) length = 2;
    else if ((lead & 0xF0) == 0xE0) length = 3;
    else if ((lead & 0xF8) == 0xF0) length = 4;
    length = std::min(length, text.size() - i);
    symbols.emplace_back(text.substr(i, length));
    i += length;
  }
  return symbols;
}

// "<0xNN>" byte tokens become raw bytes; SentencePiece "▁" and GPT-2 "Ġ"
// space markers become a plain space.
std::optional<char> parse_byte_token(std::string_view token) {
  if (token.size() != 6 || token[0] != '<' || token[1] != '0' || token[2] != 'x' ||
      token[5] != '>')
    return std::nullopt;
  const auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int high = hex(token[3]);
  const int low = hex(token[4]);
  if (high < 0 || low < 0) return std::nullopt;
  return static_cast<char>((high << 4) | low);
}

std::string normalize_piece(std::string_view piece) {
  std::string out;
  out.reserve(piece.size());
  for (std::size_t i = 0; i < piece.size();) {
    if (piece.substr(i).starts_with("\xE2\x96\x81")) {  // "▁"
      out.push_back(' ');
      i += 3;
    } else if (piece.substr(i).starts_with("\xC4\xA0")) {  // "Ġ"
      out.push_back(' ');
      i += 2;
    } else {
      out.push_back(piece[i]);
      ++i;
    }
  }
  return out;
}

std::string json_escape(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(c);
    }
  }
  out += '"';
  return out;
}

// ------------------------------------------------------- template values

struct Value {
  enum class Type { Null, Bool, Int, Double, String, List, Map };

  Type type = Type::Null;
  bool boolean = false;
  std::int64_t integer = 0;
  double real = 0.0;
  std::string text;
  std::vector<Value> list;
  std::map<std::string, Value> map;

  static Value null() { return {}; }
  static Value of(bool value) {
    Value v;
    v.type = Type::Bool;
    v.boolean = value;
    return v;
  }
  static Value of(std::int64_t value) {
    Value v;
    v.type = Type::Int;
    v.integer = value;
    return v;
  }
  static Value of(double value) {
    Value v;
    v.type = Type::Double;
    v.real = value;
    return v;
  }
  static Value of(std::string value) {
    Value v;
    v.type = Type::String;
    v.text = std::move(value);
    return v;
  }
  static Value list_of(std::vector<Value> values) {
    Value v;
    v.type = Type::List;
    v.list = std::move(values);
    return v;
  }
  static Value map_of(std::map<std::string, Value> entries) {
    Value v;
    v.type = Type::Map;
    v.map = std::move(entries);
    return v;
  }
};

bool truthy(const Value& value) {
  switch (value.type) {
    case Value::Type::Null: return false;
    case Value::Type::Bool: return value.boolean;
    case Value::Type::Int: return value.integer != 0;
    case Value::Type::Double: return value.real != 0.0;
    case Value::Type::String: return !value.text.empty();
    case Value::Type::List: return !value.list.empty();
    case Value::Type::Map: return !value.map.empty();
  }
  return false;
}

std::string to_text(const Value& value) {
  switch (value.type) {
    case Value::Type::Null: return "";
    case Value::Type::Bool: return value.boolean ? "true" : "false";
    case Value::Type::Int: return std::to_string(value.integer);
    case Value::Type::Double: {
      std::ostringstream out;
      out << value.real;
      return out.str();
    }
    case Value::Type::String: return value.text;
    case Value::Type::List: {
      std::string out;
      for (std::size_t i = 0; i < value.list.size(); ++i) {
        if (i != 0) out += ", ";
        out += to_text(value.list[i]);
      }
      return out;
    }
    case Value::Type::Map: return "{object}";
  }
  return "";
}

bool equals(const Value& a, const Value& b) {
  if (a.type == Value::Type::Int && b.type == Value::Type::Double)
    return static_cast<double>(a.integer) == b.real;
  if (a.type == Value::Type::Double && b.type == Value::Type::Int)
    return a.real == static_cast<double>(b.integer);
  if (a.type != b.type) return to_text(a) == to_text(b);
  switch (a.type) {
    case Value::Type::Null: return true;
    case Value::Type::Bool: return a.boolean == b.boolean;
    case Value::Type::Int: return a.integer == b.integer;
    case Value::Type::Double: return a.real == b.real;
    case Value::Type::String: return a.text == b.text;
    default: return to_text(a) == to_text(b);
  }
}

bool less_than(const Value& a, const Value& b) {
  if (a.type == Value::Type::Int && b.type == Value::Type::Int)
    return a.integer < b.integer;
  if (a.type == Value::Type::String && b.type == Value::Type::String)
    return a.text < b.text;
  return to_text(a) < to_text(b);
}

bool contains(const Value& container, const Value& needle) {
  switch (container.type) {
    case Value::Type::String:
      return container.text.find(to_text(needle)) != std::string::npos;
    case Value::Type::List:
      for (const Value& item : container.list) {
        if (equals(item, needle)) return true;
      }
      return false;
    case Value::Type::Map:
      return container.map.count(to_text(needle)) != 0;
    default: return false;
  }
}

// ------------------------------------------------------- expression parser

struct ExprToken {
  enum class Kind { Ident, String, Number, Operator, End };
  Kind kind = Kind::End;
  std::string text;
};

std::vector<ExprToken> lex_expression(std::string_view source) {
  std::vector<ExprToken> tokens;
  std::size_t i = 0;
  while (i < source.size()) {
    const char c = source[i];
    if (std::isspace(static_cast<unsigned char>(c))) {
      ++i;
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const std::size_t start = i;
      while (i < source.size() && (std::isalnum(static_cast<unsigned char>(source[i])) ||
                                  source[i] == '_'))
        ++i;
      tokens.push_back({ExprToken::Kind::Ident, std::string(source.substr(start, i - start))});
      continue;
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
      const std::size_t start = i;
      while (i < source.size() &&
             (std::isdigit(static_cast<unsigned char>(source[i])) || source[i] == '.'))
        ++i;
      tokens.push_back({ExprToken::Kind::Number, std::string(source.substr(start, i - start))});
      continue;
    }
    if (c == '\'' || c == '"') {
      const char quote = c;
      ++i;
      std::string text;
      while (i < source.size() && source[i] != quote) {
        if (source[i] == '\\' && i + 1 < source.size()) ++i;
        text.push_back(source[i]);
        ++i;
      }
      if (i >= source.size()) throw std::runtime_error("chat template: unterminated string");
      ++i;
      tokens.push_back({ExprToken::Kind::String, std::move(text)});
      continue;
    }
    const std::string_view two = source.substr(i, 2);
    if (two == "==" || two == "!=" || two == "<=" || two == ">=") {
      tokens.push_back({ExprToken::Kind::Operator, std::string(two)});
      i += 2;
      continue;
    }
    tokens.push_back({ExprToken::Kind::Operator, std::string(1, c)});
    ++i;
  }
  tokens.push_back({ExprToken::Kind::End, ""});
  return tokens;
}

class ExprParser {
 public:
  ExprParser(std::string_view source, const std::map<std::string, Value>& env)
      : tokens_(lex_expression(source)), env_(env) {}

  Value parse() { return parse_or(); }

 private:
  const ExprToken& peek() const { return tokens_[index_]; }
  ExprToken next() { return tokens_[index_++]; }

  bool match_operator(std::string_view op) {
    if (peek().kind == ExprToken::Kind::Operator && peek().text == op) {
      ++index_;
      return true;
    }
    return false;
  }
  bool match_ident(std::string_view word) {
    if (peek().kind == ExprToken::Kind::Ident && peek().text == word) {
      ++index_;
      return true;
    }
    return false;
  }
  void expect_operator(std::string_view op) {
    if (!match_operator(op))
      throw std::runtime_error("chat template: expected '" + std::string(op) + "'");
  }
  std::string expect_ident() {
    if (peek().kind != ExprToken::Kind::Ident)
      throw std::runtime_error("chat template: expected an identifier");
    return next().text;
  }

  Value parse_or() {
    Value value = parse_and();
    while (match_ident("or")) {
      const Value right = parse_and();
      value = Value::of(truthy(value) || truthy(right));
    }
    return value;
  }

  Value parse_and() {
    Value value = parse_comparison();
    while (match_ident("and")) {
      const Value right = parse_comparison();
      value = Value::of(truthy(value) && truthy(right));
    }
    return value;
  }

  Value parse_comparison() {
    Value value = parse_add();
    for (;;) {
      if (match_operator("==")) {
        value = Value::of(equals(value, parse_add()));
      } else if (match_operator("!=")) {
        value = Value::of(!equals(value, parse_add()));
      } else if (match_operator("<=")) {
        const Value right = parse_add();
        value = Value::of(!less_than(right, value));
      } else if (match_operator(">=")) {
        const Value right = parse_add();
        value = Value::of(!less_than(value, right));
      } else if (match_operator("<")) {
        const Value right = parse_add();
        value = Value::of(less_than(value, right));
      } else if (match_operator(">")) {
        const Value right = parse_add();
        value = Value::of(less_than(right, value));
      } else if (match_ident("in")) {
        const Value container = parse_add();
        value = Value::of(contains(container, value));
      } else {
        break;
      }
    }
    return value;
  }

  Value parse_add() {
    Value value = parse_filter();
    while (match_operator("+")) {
      const Value right = parse_filter();
      if (value.type == Value::Type::Int && right.type == Value::Type::Int) {
        value = Value::of(value.integer + right.integer);
      } else if (value.type == Value::Type::List && right.type == Value::Type::List) {
        std::vector<Value> items = value.list;
        items.insert(items.end(), right.list.begin(), right.list.end());
        value = Value::list_of(std::move(items));
      } else {
        value = Value::of(to_text(value) + to_text(right));
      }
    }
    return value;
  }

  Value parse_filter() {
    Value value = parse_unary();
    while (match_operator("|")) {
      value = apply_filter(expect_ident(), value);
    }
    return value;
  }

  Value parse_unary() {
    if (match_ident("not")) return Value::of(!truthy(parse_unary()));
    if (match_operator("-")) {
      const Value value = parse_unary();
      if (value.type == Value::Type::Int) return Value::of(-value.integer);
      if (value.type == Value::Type::Double) return Value::of(-value.real);
      return Value::of(-std::stod(to_text(value)));
    }
    return parse_postfix();
  }

  Value parse_postfix() {
    Value value = parse_primary();
    for (;;) {
      if (match_operator(".")) {
        const std::string key = expect_ident();
        value = member(value, key);
      } else if (match_operator("[")) {
        const Value key = parse_or();
        expect_operator("]");
        value = index(value, key);
      } else {
        break;
      }
    }
    return value;
  }

  Value parse_primary() {
    const ExprToken token = next();
    switch (token.kind) {
      case ExprToken::Kind::Ident: {
        if (token.text == "true") return Value::of(true);
        if (token.text == "false") return Value::of(false);
        if (token.text == "none" || token.text == "null") return Value::null();
        const auto it = env_.find(token.text);
        return it == env_.end() ? Value::null() : it->second;
      }
      case ExprToken::Kind::String: return Value::of(token.text);
      case ExprToken::Kind::Number: {
        if (token.text.find('.') != std::string::npos) return Value::of(std::stod(token.text));
        return Value::of(static_cast<std::int64_t>(std::stoll(token.text)));
      }
      case ExprToken::Kind::Operator:
        if (token.text == "(") {
          Value value = parse_or();
          expect_operator(")");
          return value;
        }
        break;
      case ExprToken::Kind::End: break;
    }
    throw std::runtime_error("chat template: unexpected token '" + token.text + "'");
  }

  static Value member(const Value& value, const std::string& key) {
    if (value.type != Value::Type::Map) return Value::null();
    const auto it = value.map.find(key);
    return it == value.map.end() ? Value::null() : it->second;
  }

  static Value index(const Value& value, const Value& key) {
    if (value.type == Value::Type::List) {
      std::int64_t position =
          key.type == Value::Type::Int ? key.integer : std::stoll(to_text(key));
      if (position < 0) position += static_cast<std::int64_t>(value.list.size());
      if (position < 0 || position >= static_cast<std::int64_t>(value.list.size()))
        return Value::null();
      return value.list[static_cast<std::size_t>(position)];
    }
    return member(value, to_text(key));
  }

  static Value apply_filter(const std::string& name, const Value& value) {
    if (name == "trim") return Value::of(trim_copy(to_text(value)));
    if (name == "lower") {
      std::string text = to_text(value);
      std::transform(text.begin(), text.end(), text.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return Value::of(std::move(text));
    }
    if (name == "upper") {
      std::string text = to_text(value);
      std::transform(text.begin(), text.end(), text.begin(),
                     [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
      return Value::of(std::move(text));
    }
    if (name == "length") {
      if (value.type == Value::Type::List) return Value::of(static_cast<std::int64_t>(value.list.size()));
      if (value.type == Value::Type::Map) return Value::of(static_cast<std::int64_t>(value.map.size()));
      return Value::of(static_cast<std::int64_t>(to_text(value).size()));
    }
    if (name == "string") return Value::of(to_text(value));
    if (name == "first") {
      if (value.type == Value::Type::List && !value.list.empty()) return value.list.front();
      return Value::null();
    }
    if (name == "last") {
      if (value.type == Value::Type::List && !value.list.empty()) return value.list.back();
      return Value::null();
    }
    if (name == "join") {
      if (value.type != Value::Type::List) return Value::of(to_text(value));
      std::string out;
      for (std::size_t i = 0; i < value.list.size(); ++i) {
        if (i != 0) out += " ";
        out += to_text(value.list[i]);
      }
      return Value::of(std::move(out));
    }
    if (name == "tojson") {
      if (value.type == Value::Type::String) return Value::of(json_escape(value.text));
      return Value::of(to_text(value));
    }
    throw std::runtime_error("chat template: unsupported filter '" + name + "'");
  }

  std::vector<ExprToken> tokens_;
  std::size_t index_ = 0;
  const std::map<std::string, Value>& env_;
};

Value evaluate(std::string_view expression, const std::map<std::string, Value>& env) {
  return ExprParser(expression, env).parse();
}

// ------------------------------------------------------- template parser

struct TemplateToken {
  enum class Kind { Text, Variable, Statement };
  Kind kind = Kind::Text;
  std::string text;
};

std::vector<TemplateToken> lex_template(std::string_view source) {
  std::vector<TemplateToken> tokens;
  std::size_t position = 0;
  bool trim_next = false;
  while (position < source.size()) {
    const std::size_t next_var = source.find("{{", position);
    const std::size_t next_stmt = source.find("{%", position);
    std::size_t next = std::min(next_var, next_stmt);
    if (next == std::string_view::npos) {
      std::string tail(source.substr(position));
      if (trim_next) ltrim_in_place(tail);
      if (!tail.empty()) tokens.push_back({TemplateToken::Kind::Text, std::move(tail)});
      break;
    }
    std::string text(source.substr(position, next - position));
    if (trim_next) {
      ltrim_in_place(text);
      trim_next = false;
    }

    const bool is_variable = source[next] == '{' && source[next + 1] == '{';
    std::size_t content_start = next + 2;
    const bool trim_left = content_start < source.size() && source[content_start] == '-';
    if (trim_left) {
      ++content_start;
      rtrim_in_place(text);
    }
    if (!text.empty()) tokens.push_back({TemplateToken::Kind::Text, std::move(text)});

    const std::string_view closing = is_variable ? "}}" : "%}";
    const std::size_t close = source.find(closing, content_start);
    if (close == std::string_view::npos) throw std::runtime_error("chat template: unterminated tag");
    const bool trim_right = close > content_start && source[close - 1] == '-';
    const std::size_t content_end = trim_right ? close - 1 : close;
    tokens.push_back({is_variable ? TemplateToken::Kind::Variable
                                  : TemplateToken::Kind::Statement,
                      trim_copy(source.substr(content_start, content_end - content_start))});
    trim_next = trim_right;
    position = close + 2;
  }
  return tokens;
}

struct TemplateBranch {
  std::string condition;
  bool is_else = false;
  std::vector<struct TemplateNode> body;
};

struct TemplateNode {
  enum class Kind { Text, Variable, If, For, Set };
  Kind kind = Kind::Text;
  std::string content;
  std::vector<TemplateBranch> branches;
  std::string loop_var;
  std::string iterable;
  std::vector<TemplateNode> body;
};

std::string first_word(std::string_view text) {
  const std::string_view trimmed = trim_view(text);
  const std::size_t space = trimmed.find_first_of(" \t");
  return std::string(trimmed.substr(0, space));
}

std::string rest_after_keyword(std::string_view text, std::string_view keyword) {
  const std::string_view trimmed = trim_view(text);
  if (!trimmed.starts_with(keyword)) return {};
  return trim_copy(trimmed.substr(keyword.size()));
}

std::vector<TemplateNode> parse_template_nodes(const std::vector<TemplateToken>& tokens,
                                               std::size_t& index,
                                               const std::set<std::string>& stops) {
  std::vector<TemplateNode> nodes;
  while (index < tokens.size()) {
    const TemplateToken& token = tokens[index];
    if (token.kind == TemplateToken::Kind::Text) {
      TemplateNode node;
      node.kind = TemplateNode::Kind::Text;
      node.content = token.text;
      nodes.push_back(std::move(node));
      ++index;
      continue;
    }
    if (token.kind == TemplateToken::Kind::Variable) {
      TemplateNode node;
      node.kind = TemplateNode::Kind::Variable;
      node.content = token.text;
      nodes.push_back(std::move(node));
      ++index;
      continue;
    }

    const std::string keyword = first_word(token.text);
    if (stops.count(keyword) != 0) return nodes;

    if (keyword == "if") {
      TemplateNode node;
      node.kind = TemplateNode::Kind::If;
      std::string condition = rest_after_keyword(token.text, "if");
      ++index;
      for (;;) {
        std::vector<TemplateNode> body =
            parse_template_nodes(tokens, index, {"elif", "else", "endif"});
        node.branches.push_back(TemplateBranch{condition, false, std::move(body)});
        if (index >= tokens.size()) throw std::runtime_error("chat template: missing endif");
        const std::string stop = first_word(tokens[index].text);
        if (stop == "elif") {
          condition = rest_after_keyword(tokens[index].text, "elif");
          ++index;
          continue;
        }
        if (stop == "else") {
          ++index;
          std::vector<TemplateNode> else_body =
              parse_template_nodes(tokens, index, {"endif"});
          node.branches.push_back(TemplateBranch{"", true, std::move(else_body)});
          if (index >= tokens.size()) throw std::runtime_error("chat template: missing endif");
        }
        ++index;  // endif
        break;
      }
      nodes.push_back(std::move(node));
    } else if (keyword == "for") {
      const std::string rest = rest_after_keyword(token.text, "for");
      const std::size_t in = rest.find(" in ");
      if (in == std::string::npos) throw std::runtime_error("chat template: malformed for");
      TemplateNode node;
      node.kind = TemplateNode::Kind::For;
      node.loop_var = trim_copy(rest.substr(0, in));
      node.iterable = trim_copy(rest.substr(in + 4));
      ++index;
      node.body = parse_template_nodes(tokens, index, {"endfor"});
      if (index >= tokens.size()) throw std::runtime_error("chat template: missing endfor");
      ++index;
      nodes.push_back(std::move(node));
    } else if (keyword == "set") {
      TemplateNode node;
      node.kind = TemplateNode::Kind::Set;
      node.content = rest_after_keyword(token.text, "set");
      if (node.content.find('=') == std::string::npos)
        throw std::runtime_error("chat template: malformed set");
      ++index;
      nodes.push_back(std::move(node));
    } else {
      throw std::runtime_error("chat template: unsupported statement '" + keyword + "'");
    }
  }
  return nodes;
}

void render_template_nodes(const std::vector<TemplateNode>& nodes,
                           std::map<std::string, Value>& env, std::string& out) {
  for (const TemplateNode& node : nodes) {
    switch (node.kind) {
      case TemplateNode::Kind::Text: out += node.content; break;
      case TemplateNode::Kind::Variable: out += to_text(evaluate(node.content, env)); break;
      case TemplateNode::Kind::Set: {
        const std::size_t eq = node.content.find('=');
        const std::string name = trim_copy(node.content.substr(0, eq));
        env[name] = evaluate(node.content.substr(eq + 1), env);
        break;
      }
      case TemplateNode::Kind::If: {
        for (const TemplateBranch& branch : node.branches) {
          if (branch.is_else || truthy(evaluate(branch.condition, env))) {
            render_template_nodes(branch.body, env, out);
            break;
          }
        }
        break;
      }
      case TemplateNode::Kind::For: {
        const Value iterable = evaluate(node.iterable, env);
        if (iterable.type != Value::Type::List)
          throw std::runtime_error("chat template: for-loop over a non-list");
        for (std::size_t i = 0; i < iterable.list.size(); ++i) {
          env[node.loop_var] = iterable.list[i];
          env["loop"] = Value::map_of({
              {"index0", Value::of(static_cast<std::int64_t>(i))},
              {"index", Value::of(static_cast<std::int64_t>(i + 1))},
              {"first", Value::of(i == 0)},
              {"last", Value::of(i + 1 == iterable.list.size())},
              {"length", Value::of(static_cast<std::int64_t>(iterable.list.size()))},
          });
          render_template_nodes(node.body, env, out);
        }
        break;
      }
    }
  }
}

std::string render_template(std::string_view source, std::map<std::string, Value> env) {
  const std::vector<TemplateToken> tokens = lex_template(source);
  std::size_t index = 0;
  const std::vector<TemplateNode> nodes = parse_template_nodes(tokens, index, {});
  std::string out;
  render_template_nodes(nodes, env, out);
  return out;
}

}  // namespace

Tokenizer Tokenizer::from_metadata(const std::map<std::string, GgufValue>& metadata) {
  Tokenizer tokenizer;

  const GgufValue* tokens = find_meta(metadata, "tokenizer.ggml.tokens");
  if (tokens == nullptr || tokens->type != GgufValueType::Array ||
      tokens->element_type != GgufValueType::String) {
    throw std::runtime_error("tokenizer: tokenizer.ggml.tokens is missing or malformed");
  }
  tokenizer.id_to_token_.reserve(tokens->array.size());
  for (const GgufValue& entry : tokens->array) tokenizer.id_to_token_.push_back(entry.string_value);
  if (tokenizer.id_to_token_.empty()) throw std::runtime_error("tokenizer: empty vocabulary");

  for (std::size_t id = 0; id < tokenizer.id_to_token_.size(); ++id) {
    const std::string& token = tokenizer.id_to_token_[id];
    tokenizer.token_to_id_.emplace(token, static_cast<TokenId>(id));
    tokenizer.max_token_bytes_ = std::max(tokenizer.max_token_bytes_, token.size());
  }

  tokenizer.token_type_.assign(tokenizer.id_to_token_.size(), 1);  // 1 = normal
  if (const GgufValue* types = find_meta(metadata, "tokenizer.ggml.token_type")) {
    if (types->type == GgufValueType::Array && types->array.size() == tokenizer.id_to_token_.size()) {
      for (std::size_t id = 0; id < types->array.size(); ++id) {
        if (const auto value = types->array[id].as_u64())
          tokenizer.token_type_[id] = static_cast<std::uint32_t>(*value);
      }
    }
  }

  if (const GgufValue* merges = find_meta(metadata, "tokenizer.ggml.merges")) {
    if (merges->type == GgufValueType::Array &&
        merges->element_type == GgufValueType::String) {
      std::uint32_t rank = 0;
      for (const GgufValue& entry : merges->array) {
        const std::string& merge = entry.string_value;
        const std::size_t space = merge.find(' ');
        if (space == std::string::npos) continue;
        tokenizer.merge_rank_.emplace(
            std::make_pair(merge.substr(0, space), merge.substr(space + 1)), rank++);
      }
    }
  }

  tokenizer.model_type_ = meta_string(metadata, "tokenizer.ggml.model").value_or("");
  tokenizer.chat_template_ = meta_string(metadata, "tokenizer.chat_template").value_or("");
  if (const auto bos = meta_u64(metadata, "tokenizer.ggml.bos_token_id"))
    tokenizer.bos_token_ = static_cast<TokenId>(*bos);
  if (const auto eos = meta_u64(metadata, "tokenizer.ggml.eos_token_id"))
    tokenizer.eos_token_ = static_cast<TokenId>(*eos);
  if (const auto unk = meta_u64(metadata, "tokenizer.ggml.unknown_token_id"))
    tokenizer.unk_token_ = static_cast<TokenId>(*unk);

  // End-of-generation set, matching llama.cpp: the EOS id plus the common chat
  // markers, which models (Qwen4 included) also sample to end a turn. Stopping
  // on only the EOS id lets generation run on after <|endoftext|>.
  {
    static constexpr std::string_view kEogMarkers[] = {
        "<|endoftext|>", "<|im_end|>", "<|end_of_text|>", "<|eot_id|>",
        "<|eom_id|>",    "<end_of_turn>", "</s>",          "<eos>",
        "<turn|>"};
    std::set<TokenId> eog;
    if (tokenizer.eos_token_ != kInvalidTokenId) eog.insert(tokenizer.eos_token_);
    for (std::size_t id = 0; id < tokenizer.id_to_token_.size(); ++id) {
      const std::string& token = tokenizer.id_to_token_[id];
      for (const std::string_view marker : kEogMarkers) {
        if (token == marker) eog.insert(static_cast<TokenId>(id));
      }
    }
    tokenizer.eog_tokens_.assign(eog.begin(), eog.end());
  }
  if (const GgufValue* add_bos = find_meta(metadata, "tokenizer.ggml.add_bos_token")) {
    if (const auto flag = add_bos->as_bool()) tokenizer.add_bos_ = *flag;
  }

  for (std::size_t id = 0; id < tokenizer.id_to_token_.size(); ++id) {
    const std::uint32_t type = tokenizer.token_type_[id];
    const bool special = type == 3 || type == 4 ||
                         static_cast<TokenId>(id) == tokenizer.bos_token_ ||
                         static_cast<TokenId>(id) == tokenizer.eos_token_ ||
                         static_cast<TokenId>(id) == tokenizer.unk_token_;
    if (special && !tokenizer.id_to_token_[id].empty())
      tokenizer.special_tokens_.emplace_back(tokenizer.id_to_token_[id], static_cast<TokenId>(id));
  }
  std::sort(tokenizer.special_tokens_.begin(), tokenizer.special_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  return tokenizer;
}

TokenId Tokenizer::token_id(std::string_view token) const {
  const auto it = token_to_id_.find(token);
  return it == token_to_id_.end() ? kInvalidTokenId : it->second;
}

std::vector<TokenId> Tokenizer::encode_greedy(std::string_view text) const {
  std::vector<TokenId> ids;
  std::string normalized(text);
  const bool spm = token_to_id_.contains("\xE2\x96\x81");  // "▁"
  if (spm) {
    std::string replaced;
    replaced.reserve(normalized.size() + 8);
    for (const char c : normalized) {
      if (c == ' ') replaced += "\xE2\x96\x81";
      else replaced.push_back(c);
    }
    normalized = std::move(replaced);
  }

  for (std::size_t i = 0; i < normalized.size();) {
    bool matched = false;
    const std::size_t limit = std::min(max_token_bytes_, normalized.size() - i);
    for (std::size_t length = limit; length >= 1; --length) {
      const TokenId id = token_id(std::string_view(normalized).substr(i, length));
      if (id == kInvalidTokenId) continue;
      ids.push_back(id);
      i += length;
      matched = true;
      break;
    }
    if (matched) continue;
    if (unk_token_ != kInvalidTokenId) ids.push_back(unk_token_);
    i += std::min<std::size_t>(4, normalized.size() - i);
  }
  return ids;
}

std::vector<TokenId> Tokenizer::encode_bpe(std::string_view text) const {
  std::vector<std::string> symbols = split_utf8(text);
  while (symbols.size() > 1) {
    std::size_t best_index = symbols.size();
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto it = merge_rank_.find({symbols[i], symbols[i + 1]});
      if (it == merge_rank_.end() || it->second >= best_rank) continue;
      best_rank = it->second;
      best_index = i;
    }
    if (best_index == symbols.size()) break;
    symbols[best_index] += symbols[best_index + 1];
    symbols.erase(symbols.begin() + static_cast<long>(best_index) + 1);
  }

  std::vector<TokenId> ids;
  for (const std::string& symbol : symbols) {
    const TokenId id = token_id(symbol);
    if (id != kInvalidTokenId) {
      ids.push_back(id);
      continue;
    }
    const std::vector<TokenId> fallback = encode_greedy(symbol);
    ids.insert(ids.end(), fallback.begin(), fallback.end());
  }
  return ids;
}

std::vector<TokenId> Tokenizer::encode_plain(std::string_view text) const {
  if (text.empty()) return {};
  return merge_rank_.empty() ? encode_greedy(text) : encode_bpe(text);
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, bool add_special) const {
  std::vector<TokenId> ids;
  if (add_special && add_bos_ && bos_token_ != kInvalidTokenId) ids.push_back(bos_token_);

  std::size_t plain_start = 0;
  std::size_t position = 0;
  while (position < text.size()) {
    const std::pair<std::string, TokenId>* match = nullptr;
    for (const auto& special : special_tokens_) {
      if (text.substr(position).starts_with(special.first)) {
        match = &special;
        break;
      }
    }
    if (match == nullptr) {
      ++position;
      continue;
    }
    const std::vector<TokenId> plain =
        encode_plain(text.substr(plain_start, position - plain_start));
    ids.insert(ids.end(), plain.begin(), plain.end());
    ids.push_back(match->second);
    position += match->first.size();
    plain_start = position;
  }
  const std::vector<TokenId> plain = encode_plain(text.substr(plain_start));
  ids.insert(ids.end(), plain.begin(), plain.end());
  return ids;
}

std::string Tokenizer::decode(std::span<const TokenId> tokens) const {
  std::string out;
  for (const TokenId id : tokens) {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) continue;
    if (!token_type_.empty() && token_type_[static_cast<std::size_t>(id)] == 3) continue;
    const std::string& token = id_to_token_[static_cast<std::size_t>(id)];
    if (const auto byte = parse_byte_token(token)) {
      out.push_back(*byte);
      continue;
    }
    out += normalize_piece(token);
  }
  return out;
}

std::string Tokenizer::render_chat_template(std::span<const ChatMessage> messages,
                                            bool add_generation_prompt) const {
  std::map<std::string, Value> env;
  std::vector<Value> message_values;
  message_values.reserve(messages.size());
  for (const ChatMessage& message : messages) {
    message_values.push_back(Value::map_of({
        {"role", Value::of(message.role)},
        {"content", Value::of(message.content)},
    }));
  }
  env["messages"] = Value::list_of(std::move(message_values));
  env["add_generation_prompt"] = Value::of(add_generation_prompt);
  if (bos_token_ != kInvalidTokenId)
    env["bos_token"] = Value::of(id_to_token_[static_cast<std::size_t>(bos_token_)]);
  if (eos_token_ != kInvalidTokenId)
    env["eos_token"] = Value::of(id_to_token_[static_cast<std::size_t>(eos_token_)]);

  if (!chat_template_.empty()) return render_template(chat_template_, std::move(env));

  const bool chatml = token_id("<|im_start|>") != kInvalidTokenId;
  std::string out;
  for (const ChatMessage& message : messages) {
    if (chatml)
      out += "<|im_start|>" + message.role + "\n" + message.content + "<|im_end|>\n";
    else
      out += message.role + ": " + message.content + "\n";
  }
  if (add_generation_prompt) out += chatml ? "<|im_start|>assistant\n" : "assistant: ";
  return out;
}

std::vector<TokenId> Tokenizer::apply_chat_template(std::span<const ChatMessage> messages,
                                                   bool add_generation_prompt) const {
  return encode(render_chat_template(messages, add_generation_prompt));
}

}  // namespace engine
