package org.example.springaiissues;

import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.transformers.TransformersEmbeddingModel;
import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

@SpringBootApplication
public class SpringaiIssuesApplication {

  public static void main(String[] args) {
    SpringApplication.run(SpringaiIssuesApplication.class, args);
  }

  @Bean
  public EmbeddingModel embeddingModel() throws Exception {
    TransformersEmbeddingModel m = new TransformersEmbeddingModel();
    m.setTokenizerResource("classpath:/models/tokenizer.json");
    m.setModelResource("classpath:/models/model.onnx");
    m.afterPropertiesSet();
    return m;
  }

  @Bean
  CommandLineRunner run(EmbeddingModel model) {
    return args -> {
      float[] embedding = model.embed("test sentence");
      System.out.println("Embedding dimension: " + embedding.length);
      // First run with 768-dim model  → prints 768
      // Second run after swapping to 384-dim model + rebuild → still prints 768
      // Expected: 384
    };
  }

}
