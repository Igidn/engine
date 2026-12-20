#include "api/json.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace engine {
namespace {

constexpr int kMaxDepth = 64;

void append_utf8(std::string& out, std::uint32_t codepoint) {
  if (codepoint <= 0x7f) {
    out.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
    out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
  } else if (codepoint <= 0xffff) {
    out.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
    out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
    out.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
  }
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view text) : text_(text) {}

  JsonValue parse() {
    skip_whitespace();
    JsonValue value = parse_value(0);
    skip_whitespace();
    if (position_ != text_.size()) error("trailing characters");
    return value;
  }

 private:
  [[noreturn]] void error(const std::string& what) const {
    throw std::runtime_error("JSON: " + what + " at offset " + std::to_string(position_));
  }

  void skip_whitespace() {
    while (position_ < text_.size() &&
           (text_[position_] == ' ' || text_[position_] == '\t' ||
            text_[position_] == '\n' || text_[position_] == '\r'))
      ++position_;
  }

  bool consume(char expected) {
    if (position_ < text_.size() && text_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  void expect(char expected) {
    if (!consume(expected)) error(std::string("expected '") + expected + "'");
  }

  JsonValue parse_value(int depth) {
    if (depth > kMaxDepth) error("nesting too deep");
    if (position_ >= text_.size()) error("unexpected end of input");
    switch (text_[position_]) {
      case '{': return parse_object(depth);
      case '[': return parse_array(depth);
      case '"': return JsonValue::string(parse_string());
      case 't':
        expect_literal("true");
        return JsonValue::boolean(true);
      case 'f':
        expect_literal("false");
        return JsonValue::boolean(false);
      case 'n':
        expect_literal("null");
        return JsonValue();
      default: return parse_number();
    }
  }

  void expect_literal(std::string_view literal) {
    if (text_.substr(position_, literal.size()) != literal) error("invalid literal");
    position_ += literal.size();
  }

  JsonValue parse_object(int depth) {
    expect('{');
    std::map<std::string, JsonValue> members;
    skip_whitespace();
    if (consume('}')) return JsonValue::object(std::move(members));
    for (;;) {
      skip_whitespace();
      if (position_ >= text_.size() || text_[position_] != '"') error("expected object key");
      std::string key = parse_string();
      skip_whitespace();
      expect(':');
      skip_whitespace();
      if (!members.emplace(std::move(key), parse_value(depth + 1)).second)
        error("duplicate object key");
      skip_whitespace();
      if (consume('}')) break;
      expect(',');
    }
    return JsonValue::object(std::move(members));
  }

  JsonValue parse_array(int depth) {
    expect('[');
    std::vector<JsonValue> values;
    skip_whitespace();
    if (consume(']')) return JsonValue::array(std::move(values));
    for (;;) {
      skip_whitespace();
      values.push_back(parse_value(depth + 1));
      skip_whitespace();
      if (consume(']')) break;
      expect(',');
    }
    return JsonValue::array(std::move(values));
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (position_ < text_.size()) {
      const char c = text_[position_++];
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (position_ >= text_.size()) error("unterminated escape");
      const char escape = text_[position_++];
      switch (escape) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t codepoint = parse_hex4();
          if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
            if (position_ + 1 >= text_.size() || text_[position_] != '\\' ||
                text_[position_ + 1] != 'u')
              error("unpaired surrogate");
            position_ += 2;
            const std::uint32_t low = parse_hex4();
            if (low < 0xdc00 || low > 0xdfff) error("invalid surrogate pair");
            codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
          } else if (codepoint >= 0xdc00 && codepoint <= 0xdfff) {
            error("unpaired surrogate");
          }
          append_utf8(out, codepoint);
          break;
        }
        default: error("invalid escape");
      }
    }
    error("unterminated string");
  }

  std::uint32_t parse_hex4() {
    if (position_ + 4 > text_.size()) error("truncated unicode escape");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[position_++];
      value <<= 4;
      if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
      else error("invalid unicode escape");
    }
    return value;
  }

  JsonValue parse_number() {
    const std::size_t start = position_;
    if (position_ < text_.size() && text_[position_] == '-') ++position_;
    while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9')
      ++position_;
    if (position_ < text_.size() && text_[position_] == '.') {
      ++position_;
      while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9')
        ++position_;
    }
    if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
      ++position_;
      if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-'))
        ++position_;
      while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9')
        ++position_;
    }
    if (position_ == start) error("expected a value");
    const std::string token(text_.substr(start, position_ - start));
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == nullptr || *end != '\0') error("invalid number");
    return JsonValue::number(value);
  }

  std::string_view text_;
  std::size_t position_ = 0;
};

void write_string(const std::string& text, std::string& out) {
  out.push_back('"');
  for (const unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          out += buffer;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
}

void write_number(double value, std::string& out) {
  const double rounded = value < 0 ? -static_cast<double>(static_cast<long long>(-value))
                                  : static_cast<double>(static_cast<long long>(value));
  if (value == rounded && value > -1e15 && value < 1e15) {
    out += std::to_string(static_cast<long long>(value));
    return;
  }
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  out += buffer;
}

void write_value(const JsonValue& value, std::string& out) {
  switch (value.type()) {
    case JsonValue::Type::Null: out += "null"; break;
    case JsonValue::Type::Bool: out += value.as_bool() ? "true" : "false"; break;
    case JsonValue::Type::Number: write_number(value.as_number(), out); break;
    case JsonValue::Type::String: write_string(value.as_string(), out); break;
    case JsonValue::Type::Array: {
      out.push_back('[');
      bool first = true;
      for (const JsonValue& element : value.as_array()) {
        if (!first) out.push_back(',');
        first = false;
        write_value(element, out);
      }
      out.push_back(']');
      break;
    }
    case JsonValue::Type::Object: {
      out.push_back('{');
      bool first = true;
      for (const auto& [key, member] : value.as_object()) {
        if (!first) out.push_back(',');
        first = false;
        write_string(key, out);
        out.push_back(':');
        write_value(member, out);
      }
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

JsonValue JsonValue::boolean(bool value) {
  JsonValue json;
  json.type_ = Type::Bool;
  json.bool_ = value;
  return json;
}

JsonValue JsonValue::number(double value) {
  JsonValue json;
  json.type_ = Type::Number;
  json.number_ = value;
  return json;
}

JsonValue JsonValue::string(std::string value) {
  JsonValue json;
  json.type_ = Type::String;
  json.string_ = std::move(value);
  return json;
}

JsonValue JsonValue::array(std::vector<JsonValue> values) {
  JsonValue json;
  json.type_ = Type::Array;
  json.array_ = std::move(values);
  return json;
}

JsonValue JsonValue::object(std::map<std::string, JsonValue> members) {
  JsonValue json;
  json.type_ = Type::Object;
  json.object_ = std::move(members);
  return json;
}

bool JsonValue::as_bool() const {
  if (type_ != Type::Bool) throw std::runtime_error("JSON: not a boolean");
  return bool_;
}

double JsonValue::as_number() const {
  if (type_ != Type::Number) throw std::runtime_error("JSON: not a number");
  return number_;
}

const std::string& JsonValue::as_string() const {
  if (type_ != Type::String) throw std::runtime_error("JSON: not a string");
  return string_;
}

const std::vector<JsonValue>& JsonValue::as_array() const {
  if (type_ != Type::Array) throw std::runtime_error("JSON: not an array");
  return array_;
}

const std::map<std::string, JsonValue>& JsonValue::as_object() const {
  if (type_ != Type::Object) throw std::runtime_error("JSON: not an object");
  return object_;
}

const JsonValue* JsonValue::find(std::string_view key) const {
  if (type_ != Type::Object) return nullptr;
  const auto it = object_.find(std::string(key));
  return it == object_.end() ? nullptr : &it->second;
}

const JsonValue& JsonValue::at(std::string_view key) const {
  const JsonValue* value = find(key);
  if (value == nullptr) throw std::out_of_range("JSON: missing key " + std::string(key));
  return *value;
}

std::size_t JsonValue::size() const {
  switch (type_) {
    case Type::Array: return array_.size();
    case Type::Object: return object_.size();
    case Type::String: return string_.size();
    default: return 0;
  }
}

JsonValue parse_json(std::string_view text) { return JsonParser(text).parse(); }

std::string to_json(const JsonValue& value) {
  std::string out;
  write_value(value, out);
  return out;
}

}  // namespace engine
