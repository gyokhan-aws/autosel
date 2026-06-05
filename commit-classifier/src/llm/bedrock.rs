// SPDX-License-Identifier: GPL-2.0
// (c) 2025, Sasha Levin <sashal@kernel.org>

use async_trait::async_trait;
use serde_json::Value;
use log::debug;

use aws_config;
use aws_sdk_bedrockruntime::Client as BedrockClient;
use aws_sdk_bedrockruntime::types::{
    ContentBlock, ConversationRole, Message as BedrockMessage,
};

use crate::llm::{Llm, LlmError};
use crate::llm::provider::{BaseLlmConfig, LlmConfig};

/// Bedrock configuration
#[derive(Debug, Clone)]
pub struct BedrockConfig {
    pub base: BaseLlmConfig,
    pub model_id: String,
    pub region: Option<String>,
}

impl Default for BedrockConfig {
    fn default() -> Self {
        Self {
            base: BaseLlmConfig {
                max_tokens: 32000,
                ..BaseLlmConfig::default()
            },
            model_id: "anthropic.claude-sonnet-4-20250514-v1:0".to_string(),
            region: None,
        }
    }
}

impl LlmConfig for BedrockConfig {
    fn from_json(json: Option<Value>) -> Result<Self, LlmError> {
        let json = json.unwrap_or(Value::Object(serde_json::Map::new()));
        let base = BaseLlmConfig::from_json(&json);

        let model_id = json.get("model_id")
            .and_then(|v| v.as_str())
            .unwrap_or("anthropic.claude-sonnet-4-20250514-v1:0")
            .to_string();

        let region = json.get("region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        Ok(Self { base, model_id, region })
    }
}

/// Bedrock LLM implementation
pub struct BedrockLlm {
    config: BedrockConfig,
    client: BedrockClient,
}

impl BedrockLlm {
    pub fn new(config: BedrockConfig) -> Result<Self, LlmError> {
        // Build the client synchronously using a temporary runtime block
        // (the caller is already in an async context, but aws-config needs its own)
        let client = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                let mut aws_config = aws_config::from_env();
                if let Some(ref region) = config.region {
                    aws_config = aws_config.region(
                        aws_config::Region::new(region.clone())
                    );
                }
                let sdk_config = aws_config.load().await;
                BedrockClient::new(&sdk_config)
            })
        });

        Ok(Self { config, client })
    }
}

#[async_trait]
impl Llm for BedrockLlm {
    async fn invoke(&self, prompt: &str) -> Result<String, LlmError> {
        if self.config.base.debug_logging {
            debug!("Invoking Bedrock model: {}", self.config.model_id);
            debug!("Prompt length: {} characters", prompt.len());
        }

        let message = BedrockMessage::builder()
            .role(ConversationRole::User)
            .content(ContentBlock::Text(prompt.to_string()))
            .build()
            .map_err(|e| LlmError::Config(format!("Failed to build message: {}", e)))?;

        let response = self.client
            .converse()
            .model_id(&self.config.model_id)
            .messages(message)
            .inference_config(
                aws_sdk_bedrockruntime::types::InferenceConfiguration::builder()
                    .max_tokens(self.config.base.max_tokens as i32)
                    .build()
            )
            .send()
            .await
            .map_err(|e| LlmError::Api(format!("Bedrock API error: {:?}", e)))?;

        // Extract text from response
        let output = response.output()
            .ok_or_else(|| LlmError::Api("No output in Bedrock response".to_string()))?;

        match output {
            aws_sdk_bedrockruntime::types::ConverseOutput::Message(msg) => {
                let mut text = String::new();
                for block in msg.content() {
                    if let ContentBlock::Text(t) = block {
                        text.push_str(t);
                    }
                }
                if text.is_empty() {
                    Err(LlmError::Api("Empty text response from Bedrock".to_string()))
                } else {
                    Ok(text)
                }
            }
            _ => Err(LlmError::Api("Unexpected response type from Bedrock".to_string())),
        }
    }
}
