# RunPod Model Handler

This is a RunPod serverless handler for a conversational AI model with multiple personality styles.

## Features

- **Multiple Styles**: Sweet, Dominant, Spicy, and Intense personalities
- **Dynamic Content Filtering**: Automatically adjusts response explicitness based on user input
- **Emoji Management**: Intelligent emoji usage based on personality style
- **Content Cleaning**: Automatic cleaning of generated responses

## API Usage

### Input Format

```json
{
  "message": "Hello, how are you?",
  "style": "Sweet",
  "max_new_tokens": 100
}
```

### Parameters

- `message` (required): The user's input message
- `style` (optional): Personality style - "Sweet", "Dominant", "Spicy", or "Intense" (default: "Sweet")
- `max_new_tokens` (optional): Maximum number of tokens to generate (default: 100)

### Output Format

```json
{
  "response": "Cleaned and processed response",
  "raw_response": "Raw generated response before cleaning",
  "style": "Sweet",
  "input_message": "Hello, how are you?"
}
```

## Style Descriptions

### Sweet
- Warm, caring, and affectionate personality
- PG-13 content level
- Uses gentle pet names sparingly
- Shows genuine interest in user's feelings

### Dominant
- Authoritative and decisive personality
- Issues clear directives
- Uses pet names while maintaining authority
- Assertive but not rude

### Spicy
- Playful and teasing personality
- Dynamically adjusts explicitness based on user input
- Uses vivid sensory language
- Maintains virtual/texting context

### Intense
- Aggressive and confrontational personality
- Uses strong language and insults
- Issues commands and rhetorical questions
- Never admits caring or missing the user

## Model Configuration

The handler uses a conversational AI model with:
- Logits processing for content control
- Emoji limiting based on personality
- Dynamic temperature and top-p sampling
- Repetition penalty and n-gram blocking

## Deployment

1. Build the Docker image:
```bash
docker build -t runpod-model .
```

2. Deploy to RunPod with the appropriate GPU configuration

3. The handler will automatically load the model on first request

## Error Handling

The handler returns error messages in the following format:
```json
{
  "error": "Error description"
}
```

Common errors:
- "No message provided" - Missing required message parameter
- "Invalid style" - Unsupported personality style
- "Generation failed" - Model inference error 