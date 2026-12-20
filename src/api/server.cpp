#include "api/server.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <utility>

#include "api/json.h"
#include "api/openai_handlers.h"
#include "api/streaming.h"

namespace engine {

struct ApiServer::Impl {
  std::string model_name;
  GenerationService* service = nullptr;
  const Tokenizer* tokenizer = nullptr;
  std::unique_ptr<httplib::Server> server;
  std::thread thread;
  std::uint16_t port = 0;
  std::atomic<bool> running{false};

  void register_routes() {
    server->Post("/v1/completions",
                 [this](const httplib::Request& request, httplib::Response& response) {
                   handle_generation(request, response, false);
                 });
    server->Post("/v1/chat/completions",
                 [this](const httplib::Request& request, httplib::Response& response) {
                   handle_generation(request, response, true);
                 });
    server->Get("/v1/models", [this](const httplib::Request&, httplib::Response& response) {
      response.set_content(to_json(models_response(model_name)), "application/json");
    });
    server->Get("/health", [this](const httplib::Request&, httplib::Response& response) {
      const GenerationService::Health health = service->health();
      response.set_content(to_json(health_response(health.waiting, health.running,
                                                   health.swapped)),
                           "application/json");
    });
  }

  void handle_generation(const httplib::Request& request, httplib::Response& response,
                         bool chat) {
    try {
      JsonValue body;
      try {
        body = parse_json(request.body);
      } catch (const std::exception& error) {
        throw ApiError(400, std::string("invalid JSON: ") + error.what());
      }
      const GenerationParams params =
          chat ? parse_chat_request(body, *tokenizer, model_name)
               : parse_completion_request(body, *tokenizer, model_name);
      const SeqId seq = service->submit({params.prompt_tokens, params.max_tokens});

      if (params.stream) {
        const std::string id = params.request_id;
        response.set_chunked_content_provider(
            "text/event-stream",
            [this, seq, id, chat](std::size_t, httplib::DataSink& sink) {
              return stream_generation(sink, seq, id, chat);
            });
        return;
      }

      std::vector<TokenId> generated;
      for (;;) {
        const GenerationService::Update update = service->next(seq);
        generated.insert(generated.end(), update.tokens.begin(), update.tokens.end());
        if (update.finished) break;
      }
      const std::string text = tokenizer->decode(generated);
      const auto prompt_tokens = static_cast<std::uint32_t>(params.prompt_tokens.size());
      const auto completion_tokens = static_cast<std::uint32_t>(generated.size());
      const JsonValue payload =
          chat ? chat_response(id_of(params), params.model, text, prompt_tokens,
                               completion_tokens)
               : completion_response(id_of(params), params.model, text, prompt_tokens,
                                     completion_tokens);
      response.set_content(to_json(payload), "application/json");
    } catch (const ApiError& error) {
      response.status = error.status();
      response.set_content(to_json(error_response(error.what())), "application/json");
    } catch (const std::exception& error) {
      response.status = 500;
      response.set_content(to_json(error_response(error.what())), "application/json");
    }
  }

  static const std::string& id_of(const GenerationParams& params) {
    return params.request_id;
  }

  bool stream_generation(httplib::DataSink& sink, SeqId seq, const std::string& id,
                         bool chat) {
    std::vector<TokenId> emitted_tokens;
    std::string emitted_text;
    bool first = true;
    for (;;) {
      GenerationService::Update update;
      try {
        update = service->next(seq);
      } catch (const std::exception& error) {
        const std::string payload = sse_event(error_response(error.what()));
        sink.write(payload.data(), payload.size());
        return false;
      }

      emitted_tokens.insert(emitted_tokens.end(), update.tokens.begin(),
                            update.tokens.end());
      const std::string text = tokenizer->decode(emitted_tokens);
      const std::string delta =
          text.size() > emitted_text.size() ? text.substr(emitted_text.size()) : "";
      emitted_text = text;

      if (!delta.empty() || first) {
        const JsonValue chunk =
            chat ? chat_stream_chunk(id, model_name, delta, first, false)
                 : completion_stream_chunk(id, model_name, delta, false);
        const std::string payload = sse_event(chunk);
        if (!sink.write(payload.data(), payload.size())) {
          service->cancel(seq);
          return false;
        }
        first = false;
      }

      if (!update.finished) continue;
      const JsonValue last = chat ? chat_stream_chunk(id, model_name, "", false, true)
                                  : completion_stream_chunk(id, model_name, "", true);
      const std::string last_payload = sse_event(last);
      if (!sink.write(last_payload.data(), last_payload.size())) {
        service->cancel(seq);
        return false;
      }
      const std::string done = sse_done();
      sink.write(done.data(), done.size());
      sink.done();
      return true;
    }
  }
};

ApiServer::ApiServer(std::string model_name, GenerationService& service,
                     const Tokenizer& tokenizer)
    : impl_(std::make_unique<Impl>()) {
  impl_->model_name = std::move(model_name);
  impl_->service = &service;
  impl_->tokenizer = &tokenizer;
}

ApiServer::~ApiServer() { stop(); }

bool ApiServer::start(std::uint16_t port) {
  if (impl_->running) return true;
  impl_->server = std::make_unique<httplib::Server>();
  impl_->register_routes();

  int bound = -1;
  if (port == 0) {
    bound = impl_->server->bind_to_any_port("127.0.0.1");
  } else if (impl_->server->bind_to_port("127.0.0.1", port)) {
    bound = port;
  }
  if (bound <= 0) {
    impl_->server.reset();
    return false;
  }
  impl_->port = static_cast<std::uint16_t>(bound);
  impl_->running = true;
  Impl* impl = impl_.get();
  impl_->thread = std::thread([impl] {
    impl->server->listen_after_bind();
    impl->running = false;
  });
  return true;
}

void ApiServer::stop() {
  if (impl_->server) impl_->server->stop();
  if (impl_->thread.joinable()) impl_->thread.join();
  impl_->running = false;
  impl_->server.reset();
}

std::uint16_t ApiServer::port() const { return impl_->port; }
bool ApiServer::running() const { return impl_->running; }

}  // namespace engine
